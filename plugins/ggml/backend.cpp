// SPDX-License-Identifier: MIT OR Apache-2.0
/* The ggml backend of libskein: a program becomes one ggml graph per input shape signature (SK_BACKEND_STATIC_SHAPES), run on one ggml device
 * (ggml-vulkan, ggml-cuda, ggml-hip, ggml-metal, ggml-cpu: whatever the ggml build has).
 *
 * Numerics. Operations of Float16 and BFloat16 values are computed in Float32 and rounded back (as the reference backend's decompositions do); integer
 * values (Int64 positions and token ids, Int8/UInt8/Int16/UInt16) are held as Int32 and their arithmetic (add, sub, mul, floor_divide, remainder,
 * arange, the casts) runs in Float32, exact below 2^24 in magnitude; Bool values are Float32 0 and 1 (held()); Float64 only where it is only cast
 * to Float32. A product's weight made of captured tensors alone (an FP8 weight times its scales) is made on the host once per plan (folded()). A product with a block-quantised weight multiplies in floating point: ggml's integer dot products, which quantise the
 * activation to 8 bits, are turned off on Vulkan (GGML_VK_DISABLE_MMVQ), and Metal has none; on CUDA and the CPU, where they cannot be turned off, the
 * weight is dequantised once into a dense matrix (NOTES.md), except a Q4_K weight on CUDA at matmul precision 'medium': it keeps its blocks and the
 * product is the plugin's own (marlin.cu: fp16 values, fp32 sums; option q4k_mma=off: the dense matrix). Numerics 'mixed' (a Q8_1 activation,
 * what 'auto' is under prefer 'speed' on CUDA and the CPU): llama.cpp's integer products, except a Q4_K product of q4k_mma_rows rows on CUDA: the
 * plugin's own of the activation's source. The
 * 4-bit AWQ product (matmul_nbits, group 32) on CUDA (round 91) is the plugin's own (awq.cu, docs/design/quant-matvec.md: the weight's own 4-bit
 * values, q - z exact, each group's sum in Float32 times s; option awq_kernel=off for what follows). Elsewhere it multiplies the exact weights
 * (q - z) s: with zero points they are Q5_0 blocks (d = s, the 5-bit value q - z + 16), without them Q4_0 (q - 8); on ggml-cpu (and for Float32
 * scales) a dense Float32 matrix (NOTES.md), except under numerics 'mixed' with a Q8_1 activation: ggml's integer product of the weight as
 * libskein's loader converts it (Q4_1, d = s, m = -z s rounded to Float16: the weight is not exact where z s has more than 11 significant bits).
 * argmax as skein_std writes it (the first index of the largest) is found exactly with ggml_argmax (Tr::argmax).
 *
 * Claims: rms_norm, silu, gelu, softmax (last axis), softplus (ggml's, else its decomposition in ggml's operations), rope, attention without a mask (ggml's
 * flash attention), attention_kv (the same with the cache written in place), gated_delta_rule with dk == dv (ggml_gated_delta_net),
 * causal_conv1d (ggml_ssm_conv), matmul_nbits. Fused: silu(a) * b (ggml's GLU, in the product's dtype). Everything else arrives as primitives; a step it cannot translate fails the plan only if a result needs it. Device tensors are
 * kDLExtDev, id 100 + the ggml device index, with the plugin's tensor as their data pointer: libskein hands them back to this plugin
 * (transfer, copy, or as inputs, which are used where they are). PHP: Skein\ggml\Device.
 * (transfer, copy, or as inputs, which are used where they are). */
#include "skein_plugin.h"
#include <cassert>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"              /* (ggml_type_traits_cpu: cpu_dot_q8_0(), looked up at run time) */
#include "ggml-backend-impl.h"   /* (graph_optimize: ggml/src of the pinned tree) */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "ggml-impl.h"           /* (struct ggml_cgraph, ggml_custom_op_params) */
#pragma GCC diagnostic pop
#include "order_src.h"
#include "vision.h"              /* (the own operations of convolutional models: conv2d, the norms, nearest upsampling, attention and products of many rows) */

#include <chrono>
#include <thread>
#include <algorithm>
#include <future>
#include <cfloat>
#include <cmath>
#include <dlfcn.h>
#ifdef __linux__
#include <link.h>
#endif
#include <unistd.h>
#include <sys/utsname.h>
#include <sys/mman.h>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csetjmp>
#include <cinttypes>
#include <unordered_set>
#include <queue>
#include <unordered_map>
#include <functional>
#include <deque>
#include "tp_coll.h"   /* (tp round 3) tensor parallelism's device collectives */
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <map>
#include <fcntl.h>
#include <array>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#ifdef SKEIN_GGML_CUDA_KERNELS
/* a Float16 weight's product of this many rows or more is vision.cu's staged product (Tr::mul_mat_f32()): past the row counts of a batched
 * decode, whose kernels are chosen by measurement (autoTune); option linear_kernel=off */
constexpr int64_t LINEAR_ROWS = 128;
/* option f16_sums=on: those products summed in Float16 where a row has at most this many products (the rounding of a Float16 sum grows with its
 * length; the option is a looser contract the caller asks for, never a default) */
constexpr int64_t F16_SUMS_K = 8192;

/* (round 96) every copy between host memory and a tensor goes through these: a piece at a time, never across the edge of a registered (mapped)
 * range (skein_host_cut(), run_graph.cu). ggml's own names are defined to them below */
extern "C" size_t skein_host_cut(const void *p, size_t n);
static void sk_tensor_set(ggml_tensor *t, const void *d, size_t off, size_t n)
{
	for (size_t k; n; n -= k, d = (const char *)d + k, off += k) ggml_backend_tensor_set(t, d, off, k = skein_host_cut(d, n));
}
static void sk_tensor_get(const ggml_tensor *t, void *d, size_t off, size_t n)
{
	for (size_t k; n; n -= k, d = (char *)d + k, off += k) ggml_backend_tensor_get(t, d, off, k = skein_host_cut(d, n));
}
static void sk_tensor_set_async(ggml_backend_t be, ggml_tensor *t, const void *d, size_t off, size_t n)
{
	for (size_t k; n; n -= k, d = (const char *)d + k, off += k) ggml_backend_tensor_set_async(be, t, d, off, k = skein_host_cut(d, n));
}
static void sk_tensor_get_async(ggml_backend_t be, const ggml_tensor *t, void *d, size_t off, size_t n)
{
	for (size_t k; n; n -= k, d = (char *)d + k, off += k) ggml_backend_tensor_get_async(be, t, d, off, k = skein_host_cut(d, n));
}
#define ggml_backend_tensor_set sk_tensor_set
#define ggml_backend_tensor_get sk_tensor_get
#define ggml_backend_tensor_set_async sk_tensor_set_async
#define ggml_backend_tensor_get_async sk_tensor_get_async
#endif

/* nodes i0 .. i1 - 1 of a graph as a graph of their own, as ggml_graph_view() of ggml-impl.h makes it (not exported since ggml 1.0) */
static ggml_cgraph graph_view(ggml_cgraph *g, int i0, int i1)
{
	ggml_cgraph v = *g;
	v.size = 0; v.n_nodes = i1 - i0; v.n_leafs = 0; v.nodes = g->nodes + i0; v.grads = nullptr; v.grad_accs = nullptr; v.leafs = nullptr; v.uid = 0;
	return v;
}

#ifdef SKEIN_GGML_PREC_ACC
/* (ggml 1.0) one setter of an operation's accumulation precision, ggml_prec_set_acc(), in place of one per operation */
static inline void ggml_mul_mat_set_prec(ggml_tensor *a, ggml_prec p) { ggml_prec_set_acc(a, p); }
static inline void ggml_flash_attn_ext_set_prec(ggml_tensor *a, ggml_prec p) { ggml_prec_set_acc(a, p); }
#endif

namespace {

const sk_host_api *host;
/* (cleanup round 1) the threads of ggml-cpu's runs and of the plugin's own host work: libskein's one decision (sk_host_api.host_threads: the physical
 * cores the process may run on, within its CPU quota); a libskein before it: half the hardware threads, as before */
static unsigned host_threads()
{
	if (host && host->struct_size >= offsetof(sk_host_api, host_threads) + sizeof host->host_threads && host->host_threads) return std::max(1u, (unsigned)host->host_threads());
	return std::max(1u, std::thread::hardware_concurrency() / 2);
}
constexpr int DEV_BASE = 100;
/* the plugin's state (devices, weight caches, plans) is touched by the runs of the async worker and by the caller's thread: one lock */
std::recursive_mutex g_mu;
/* per device: what uses it one thing at a time (a run, a compile, an upload, a copy); always taken before g_mu. A run lets g_mu go while its graph
 * computes, so the graphs of different devices compute at the same time (a pipeline's stages) while everything else stays serialised as before */
constexpr int MAX_DEVS = 32;
std::recursive_mutex dev_mu[MAX_DEVS];
struct DevLock {
	int a = -1, b = -1;
	DevLock(int x, int y = -1)
	{
		if (x > y) std::swap(x, y);   /* (in index order) */
		if (x >= 0 && x < MAX_DEVS) { a = x; dev_mu[a].lock(); }
		if (y >= 0 && y < MAX_DEVS && y != x) { b = y; dev_mu[b].lock(); }
	}
	~DevLock() { if (b >= 0) dev_mu[b].unlock(); if (a >= 0) dev_mu[a].unlock(); }
};

/* SK_E_VALUE for values this device cannot run that another can (the detail {"elsewhere":true}): a placement runs that stage on the host instead
 * (round 86); alone, the error is the caller's */
static sk_status fail_elsewhere(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static sk_status fail_elsewhere(const char *fmt, ...)
{
	char buf[600];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	host->fail_detail(SK_E_VALUE, buf, "{\"elsewhere\":true}");
	return SK_E_VALUE;
}
sk_status fail(sk_status st, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
sk_status fail(sk_status st, const char *fmt, ...)
{
	char buf[600];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	if (getenv("SKEIN_GGML_TRACE")) fprintf(stderr, "ggml plugin: %s\n", buf);
	host->fail(st, buf);
	return st;
}

/* ---- devices ---- */

struct Dev {
	ggml_backend_dev_t dev = nullptr;
	ggml_backend_t be = nullptr;          /* made on first use */
	std::string start_error;              /* (compiler 4) why the device did not start at its first use (empty: started, or not yet asked): it is then
	                                       * listed with SK_DEVICE_UNAVAILABLE, and every plan or buffer there fails with this */
	ggml_backend_t probe_be = nullptr;    /* the precision probes' own instance (product_exact(), tanh_exact()), made with be, its cuBLAS handle too
	                                       * (cublas_ready()): before, each probe made an instance of its own, and with it a handle at its product */
	std::string name;                     /* "ggml-vulkan:0" */
	std::string phys;
	bool float_qmm = false;               /* its products with block-quantised weights multiply in floating point (the activation is not quantised):
	                                       * ggml-vulkan with MMVQ off, ggml-metal (mul_mv reads float activations; mul_mm, for batches over 8,
	                                       * stages them as half, as llama.cpp's Metal does). ggml-cuda and ggml-cpu quantise the activation. */
	bool cpu = false;                     /* ggml-cpu: also its Float16 x Float32 products round the activation to Float16 */
	bool vulkan = false;                  /* ggml-vulkan */
	bool cuda = false;                    /* ggml-cuda. Its binary operations, and ggml-cpu's, claim Float32 x Float16 -> Float32 but cannot do it (binbcast.cu reads
	                                       * the Float16 operand as Float32 and asserts; binary-ops.cpp aborts): only ggml-vulkan's are given that */
	bool metal = false;                   /* ggml-metal: claims MUL_MAT of every block-quantised weight with a Float16 activation, but has only the
	                                       * Float32 activation's matrix-vector kernels (kernel_mul_mv_q5_0_f16 does not exist: a failed pipeline at run time) */
	bool unified = false;                 /* its memory is the host's (ggml-cpu, Metal on Apple silicon): physical id "host", reported host-accessible */
	/* the precision of its batched Float32 x Float32 products (sk_precision): measured on the device when it is first planned for
	 * (product_class()), not taken from its name. ggml-cpu: Float32. ggml-cuda (RTX 3090): its inputs truncated to 11 bits (TF32), Float32 range:
	 * 'high'. ggml-vulkan (RTX 3090, round 40; rounds 27-28 measured TF32-class): products of more than 8 rows stage the inputs as Float16 (INF for
	 * inputs over 65504), those of 8 rows or fewer are Float32, as ggml-metal's (Apple M-series): 0, chunk_rows 8. ggml 1.0's ggml-vulkan on the
	 * 3090: products of more than 4 rows Float16-staged: 0, chunk_rows 4 */
	int precision = SK_PRECISION_HIGHEST;
	int tanh_f32 = -1;      /* (ternary round 4) ggml's tanh within Float32's accuracy on this device (tanh_exact()): 1, 0, -1 not measured yet */
	int chunk_rows = 0;     /* products of at most this many rows are Float32 on a device whose batched ones are below 'high' (product_class()) */
	bool measured = false;
	const char *class_from = "";   /* "measured" in this process, "cache": read from the cache of earlier processes (plan_info) */
	int probe_retries = 0;         /* probes that could not run (each tried again, up to four times; plan_info, a notice) */
	uint64_t total = 0;
	uint64_t free = 0;      /* free when found (ggml_backend_dev_memory) */
	sk_backend_device info{};
	void *nvml = nullptr;   /* (cleanup 3) NVML's handle of the card (ggml-cuda): what this process holds on it, proc_used() */
	/* (cleanup 3) what the device holds for ggml and its libraries besides the plans' buffers, measured with proc_used(): fixed, the process's use of
	 * the card when the device's backend was made (the CUDA context and what was loaded into it); temps, what the operations of runs grew it by and
	 * kept (ggml-cuda's pools, the plugin's own kernels' scratch, cuBLAS's workspaces, kernels loaded, CUDA graphs). UINT64_MAX: not measured.
	 * temp_high: the largest temp_bound() of a plan let compile there (the device's temporaries where nothing is measured). Written under the
	 * device's lock, read without it (plan_memory_kinds) */
	uint64_t fixed = UINT64_MAX, temps = UINT64_MAX, temp_high = 0;
	/* (cleanup, Q2) what the driver calls free but an allocation does not get: learned from an allocation of n bytes that failed while the driver said
	 * free >= n (reserve = free - n; oom()), subtracted from dev_free() from then on. Per device, for this process; not kept (it depends on the
	 * driver, the other processes and the card's fragmentation at that time) */
	uint64_t reserve = 0;
};
std::vector<Dev> devs;
std::vector<sk_backend_device> dev_list;
std::mutex mu;

uint64_t proc_used(int d);
/* (compiler 4) ggml-cuda makes a backend's cuBLAS handle and its 4 MiB workspace at its first product through cuBLAS, and aborts the process when
 * that fails: a run on a card full by then aborted instead of failing for memory. skein_cublas_ready() (cublas_ready.cu) makes them with the error
 * returned: for the runs' backend and the probes' when they are made, and again before a plan of the device (compile_front()) and before each
 * probe while they are not there. A plugin built without its own CUDA kernels cannot reach ggml-cuda's context: as before */
#ifdef SKEIN_GGML_CUDA_KERNELS
extern "C" int skein_cublas_ready(ggml_backend_t be);
extern "C" int skein_cuda_pci(int device, char *buf, int n);   /* (cublas_ready.cu) */
#include "dev_oom.h"
static bool cublas_ready(ggml_backend_t be) { return skein_cublas_ready(be) == 0; }
#else
static bool cublas_ready(ggml_backend_t) { return true; }
static int skein_cuda_pci(int, char *, int) { return 1; }   /* (no PCI id without the plugin's CUDA part: ggml's props, as before) */
#endif
/* the probes' backend of device d (made, and warmed, with the device's backend when that is made first), and the lock around its use: one
 * probe at a time on it. Before, each probe made an instance of its own, and with it cuBLAS's handle at its product */
static std::mutex probe_be_mu;
ggml_backend_t backend_of(int d);
static ggml_backend_t probe_backend(int d)
{
	backend_of(d);
	return devs[d].probe_be;
}
uint64_t dev_free(int d);
uint64_t dev_free_raw(int d);
ggml_backend_t backend_of(int d)
{
	std::lock_guard<std::mutex> g(mu);
	if (!devs[d].be && devs[d].start_error.empty()) {
		/* (compiler 4) the device starts here, at its first plan or buffer, not when the plugin lists it: a process whose graphs run elsewhere holds
		 * nothing on the card (a project on ggml-cpu took 719 MiB of the 3090 through CUDA, 433 MiB through Vulkan). ggml-vulkan makes its VkDevice
		 * here, and throws where that fails (a process short of memory: device_start_fails.phpt); the device is then unavailable, said why */
		try {
			devs[d].be = ggml_backend_dev_init(devs[d].dev, nullptr);
			if (!devs[d].be) throw std::runtime_error("ggml made no backend for it");
			if (devs[d].cuda) cublas_ready(devs[d].be);   /* (before the fixed part is read: the handle and its workspace are of it) */
			if (!devs[d].probe_be && !devs[d].cpu && (devs[d].probe_be = ggml_backend_dev_init(devs[d].dev, nullptr)) && devs[d].cuda) cublas_ready(devs[d].probe_be);
			dev_list[d].value_alignment = (uint32_t)ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(devs[d].dev));
		} catch (const std::exception &e) { devs[d].start_error = e.what(); }
		catch (...) { devs[d].start_error = "an exception of ggml's"; }
		if (!devs[d].start_error.empty()) {
			if (devs[d].be) ggml_backend_free(devs[d].be);
			if (devs[d].probe_be) ggml_backend_free(devs[d].probe_be);
			devs[d].be = devs[d].probe_be = nullptr;
			dev_list[d].flags |= SK_DEVICE_UNAVAILABLE;
			return nullptr;
		}
		/* (cleanup 3) the device's fixed part: what the process holds there before any buffer of the plugin's (every buffer is made through this
		 * backend). ggml-cpu: none of its own (its graphs' work memory is a temporary). Other GPUs: not known */
		devs[d].fixed = devs[d].cpu ? 0 : proc_used(d);
	}
	return devs[d].be;
}

/* (compiler 4) SK_OK: device d started (backend_of()); else the error of its start, said for the call that needs it */
sk_status dev_start(int d)
{
	if (backend_of(d)) return SK_OK;
	return fail(SK_E_DEVICE, "ggml: %s did not start (%s); it is unavailable in this process", devs[d].name.c_str(), devs[d].start_error.c_str());
}

/* what tensor t takes in a buffer of type bt: its allocation size padded to the buffer's alignment, as ggml lays the tensors of a context or a
 * graph out (widen round 13: the memory gate's RNN forward on ggml-cuda, 1 KB of small weights, held 0.487 of its estimate counting the bare
 * bytes). One figure for every count of a plan's memory (cleanup 3: it was written out at five places) */
uint64_t padded_size(ggml_backend_buffer_type_t bt, const ggml_tensor *t) { return GGML_PAD(ggml_backend_buft_get_alloc_size(bt, t), ggml_backend_buft_get_alignment(bt)); }

/* Whether the device's Float32 product of `rows` rows (a batch of B) gives the Float32 result for an operand value v at x[0] and 1 + 2^-k at
 * w[0] (the rest of w ones, of x zero but for a 1 in each other row; K = 256: a device may pick its kernel by K, ggml-metal its batched one from K = 64 on, which K = 32 never reached, so that
 * ggml-metal measured as Float32 and its products of more rows were not exact, round 46): within 2^-22 of it. v = 2^17 tests the range (Float16 staging: INF), v = 1 + 2^-20 the inputs' bits (TF32
 * truncates them to 11), v = 1 + 2^-10 with k = 10 whether 11-bit inputs multiply and add exactly (what mul_mat_exact() needs). 1: exact, 0: not,
 * -1: the probe did not run (no memory on a shared GPU at that moment): no answer, never 'not exact' (product_class()) */
int product_exact(int d, int64_t rows, int64_t B, float v, int k, int64_t N = 4)
{
	const int64_t K = 256;
	ggml_init_params ip = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
	ggml_context *c = ggml_init(ip);
	ggml_tensor *w = ggml_new_tensor_3d(c, GGML_TYPE_F32, K, N, 1), *x = ggml_new_tensor_3d(c, GGML_TYPE_F32, K, rows, B);
	ggml_tensor *r = ggml_mul_mat(c, w, x);
	ggml_mul_mat_set_prec(r, GGML_PREC_F32);
	ggml_cgraph *gf = ggml_new_graph(c);
	ggml_build_forward_expand(gf, r);
	static std::map<int, int> fail_left;   /* (test hook: SKEIN_GGML_PROBE_FAIL=n, the first n probes of each device fail as an allocation does;
	                                        * product_class() holds its lock around every call) */
	if (const char *e = getenv("SKEIN_GGML_PROBE_FAIL")) {
		auto it = fail_left.emplace(d, atoi(e)).first;
		if (it->second > 0) { it->second--; ggml_free(c); return -1; }
	}
	ggml_backend_t be = probe_backend(d);   /* (the probes' instance, not the runs': no lock of the runs is needed, whatever runs) */
	std::lock_guard<std::mutex> pl(probe_be_mu);
	if (be && devs[d].cuda && !cublas_ready(be)) { ggml_free(c); return -1; }   /* (no memory for cuBLAS's handle: the probe did not run) */
	ggml_backend_buffer_t buf = be ? ggml_backend_alloc_ctx_tensors(c, be) : nullptr;
	int ok = -1;   /* (-1: the probe did not run: no backend, no memory, a failed compute; it says nothing of the products) */
	if (buf) {
		std::vector<float> wv(K * N, 1.0f), xv(K * rows * B, 0.0f), rv(N * rows * B);   /* (the rest of x zero: the result is the one product, whose bits
		                                                                                     * Float32 keeps; next to a sum of 255 ones it could not show
		                                                                                     * TF32's rounding, round 59) */
		wv[0] = 1.0f + std::ldexp(1.0f, -k);
		xv[0] = v;
		for (int64_t q = 1; q < rows * B; q++) xv[q * K + 1] = 1.0f;   /* (the other rows: a value, so that a kernel has rows to compute) */
		ggml_backend_tensor_set(w, wv.data(), 0, wv.size() * 4);
		ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * 4);
		if (ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS) {
			ggml_backend_tensor_get(r, rv.data(), 0, rv.size() * 4);
			double want = (double)v * wv[0];
			ok = std::fabs(rv[0] - want) <= std::ldexp(std::fabs(want), -22) ? 1 : 0;
		}
		ggml_backend_buffer_free(buf);
	}
	ggml_free(c);
	return ok;
}
/* (ternary round 4) whether ggml's tanh on device d is Float32's tanh: every value within 2^-21 of tanh (libm's tanhf and CUDA's are within 2 ulp,
 * 2^-22). Not on black's RTX PRO 6000: ggml-cuda is built with -use_fast_math, under which CUDA 13's nvcc makes tanhf the tanh.approx.f32
 * instruction (2^-11 relative error; tanh(1) 0.76160097 against 0.76159416); CUDA 12's did not. 1: Float32's, 0: not, -1: the probe did not run */
int tanh_exact(int d)
{
	static const float xs[] = { 1e-4f, -3e-3f, 0.0625f, 0.3f, -0.5f, 0.75f, 1.0f, -1.5f, 2.0f, 3.0f, -4.5f, 7.0f, 0.9f, -0.1f, 1.25f, 0.6f };
	const int64_t n = sizeof xs / sizeof xs[0];
	ggml_init_params ip = { 4 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
	ggml_context *c = ggml_init(ip);
	ggml_tensor *x = ggml_new_tensor_1d(c, GGML_TYPE_F32, n), *r = ggml_tanh(c, x);
	ggml_cgraph *gf = ggml_new_graph(c);
	ggml_build_forward_expand(gf, r);
	ggml_backend_t be = probe_backend(d);
	std::lock_guard<std::mutex> pl(probe_be_mu);
	ggml_backend_buffer_t buf = be ? ggml_backend_alloc_ctx_tensors(c, be) : nullptr;
	int ok = -1;
	if (buf) {
		float rv[sizeof xs / sizeof xs[0]];
		ggml_backend_tensor_set(x, xs, 0, sizeof xs);
		if (ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS) {
			ggml_backend_tensor_get(r, rv, 0, sizeof rv);
			ok = 1;
			for (int64_t i = 0; i < n; i++) { double t = std::tanh((double)xs[i]); if (std::fabs(rv[i] - t) > std::ldexp(std::fabs(t), -21)) ok = 0; }
		}
		ggml_backend_buffer_free(buf);
	}
	ggml_free(c);
	return ok;
}
/* the identity a device's product class is cached under: the device (its description, its PCI id), the drivers (the kernel's release, NVIDIA's
 * module), this plugin's build and the ggml backend library's (an upgrade of either measures again) */
static std::string file_hash(const void *sym)
{
	Dl_info di;
	if (!sym || !dladdr(sym, &di) || !di.dli_fname) return "?";
	uint64_t x = 1469598103934665603ull;
	if (FILE *f = fopen(di.dli_fname, "rb")) {
		char buf[1 << 16];
		size_t n;
		while ((n = fread(buf, 1, sizeof buf, f)) > 0) for (size_t i = 0; i < n; i++) { x ^= (uint8_t)buf[i]; x *= 1099511628211ull; }
		fclose(f);
	}
	char h[17];
	snprintf(h, sizeof h, "%016" PRIx64, x);
	return h;
}
static std::string class_key(int d)
{
	ggml_backend_dev_props props{};
	ggml_backend_dev_get_props(devs[d].dev, &props);
	std::string k = devs[d].name + "|" + (ggml_backend_dev_description(devs[d].dev) ? ggml_backend_dev_description(devs[d].dev) : "") + "|" + (props.device_id ? props.device_id : "");
	struct utsname u;
	if (uname(&u) == 0) k += std::string("|") + u.release;
	if (FILE *f = fopen("/proc/driver/nvidia/version", "r")) {
		char line[512];
		if (fgets(line, sizeof line, f)) { std::string l = line; while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.pop_back(); k += "|" + l; }
		fclose(f);
	}
	static std::string own = file_hash((const void *)&file_hash);
	k += "|plugin " + own + "|ggml " + file_hash((const void *)devs[d].dev->iface.get_props);
	for (char &c : k) if (c == '\t' || c == '\n') c = ' ';
	return k;
}
static std::string class_file() { const char *c = host->cache_dir ? host->cache_dir() : nullptr; return c && *c ? std::string(c) + "/ggml-f32-products.tsv" : std::string(); }

/* the class of a GPU's batched Float32 products: Float32 ('highest'), 11-bit inputs in Float32 range ('high'; 'highest' by mul_mat_exact()), or
 * less (0: Float16-staged), then the most rows (8, 4, 2 or 1) whose products are Float32 (chunk_rows: ggml's matrix-vector kernels;
 * Tr::mul_mat_rows()). A function of the device: measured by exact bits (never timed), once per device identity (class_key()) and kept in
 * <cache dir>/ggml-f32-products.tsv, which later processes read. A probe that cannot run (no memory at that moment on a GPU other processes
 * use) is tried again, three times more; one that still cannot is an error, never a lower class (it was: the device measured 0, or a
 * chunk_rows of fewer rows, and its products changed from one process to the next). false: why says so. */
bool product_class(int d, char *why = nullptr, size_t whylen = 0)
{
	static std::mutex probe_mu;
	std::lock_guard<std::mutex> lk(probe_mu);
	Dev &x = devs[d];
	if (x.measured || x.cpu) { x.measured = true; return true; }
	const std::string key = class_key(d), file = class_file();
	if (!file.empty() && !getenv("SKEIN_GGML_PROBE_FAIL"))
		if (FILE *f = fopen(file.c_str(), "r")) {   /* (the last line of this identity) */
			char line[4096];
			while (fgets(line, sizeof line, f)) {
				char *t1 = strchr(line, '\t'), *t2 = t1 ? strchr(t1 + 1, '\t') : nullptr;
				if (!t2 || std::string(line, t1 - line) != key) continue;
				x.precision = atoi(t1 + 1);
				x.chunk_rows = atoi(t2 + 1);
				x.measured = true;
				x.class_from = "cache";
			}
			fclose(f);
			if (x.measured) return true;
		}
	const float big = 131072.0f, fine = 1.0f + std::ldexp(1.0f, -20), tf = 1.0f + std::ldexp(1.0f, -10);   /* (big: 2^17, beyond Float16's range, one bit) */
	bool failed = false;
	auto probe = [&](int64_t rows, int64_t B, float v, int k, int64_t N) {
		for (int a = 0; a < 4; a++) {
			int r = product_exact(d, rows, B, v, k, N);
			if (r >= 0) return r == 1;
			x.probe_retries++;
			std::this_thread::sleep_for(std::chrono::milliseconds(50 << (2 * a)));   /* (50, 200, 800 ms: another process's memory may be let go) */
		}
		failed = true;
		return false;
	};
	/* the worst of a few sizes: a device picks its kernel by size (round 59: ggml-cuda's product of 4 weight rows and 16 x 2 rows took an exact
	 * Float32 kernel, larger ones cuBLAS with TF32 math, so ggml-cuda measured 'highest' and its products of 'highest' were TF32: a Float32 model
	 * on CUDA computed below Float32, Stable Diffusion's images 0.06 from the CPU's) */
	const int64_t shapes[][3] = { { 4, 16, 2 }, { 64, 64, 1 }, { 256, 512, 1 } };   /* (weight rows N, rows, batch) */
	auto every = [&](float v, int k) { for (auto &sh : shapes) if (!probe(sh[1], sh[2], v, k, sh[0])) return false; return true; };
	int prec, rows = 0;
	if (every(big, 20) && every(fine, 20)) prec = SK_PRECISION_HIGHEST;
	else if (!failed && every(big, 10) && every(tf, 10)) prec = SK_PRECISION_HIGH;
	else {
		prec = 0;
		/* (ggml 1.0: ggml-vulkan's matrix-vector kernels take up to 4 columns where the device has cooperative matrices 2, 8 elsewhere; more
		 * columns are Float16-staged) the most rows, of 8, 4, 2, 1, whose products are Float32 */
		for (int r : { 8, 4, 2, 1 })
			if (!failed && probe(r, 1, big, 20, 4) && probe(r, 1, fine, 20, 4)) { rows = r; break; }
	}
	if (x.probe_retries) host->log(failed ? SK_HINT_WARNING : SK_HINT_INFO, (x.name + ": the probe of its Float32 products could not run " + std::to_string(x.probe_retries) + " time(s) (no memory on the device at that moment)" + (failed ? "; no class is assumed" : "; it ran when tried again")).c_str());
	if (failed) {
		if (why && whylen) snprintf(why, whylen, "%s: the class of its Float32 products could not be measured (the probe, a few kilobytes, found no memory on the device, four times): no plan is made on an assumed class", x.name.c_str());
		return false;
	}
	x.precision = prec;
	x.chunk_rows = rows;
	x.measured = true;
	x.class_from = "measured";
	if (!file.empty() && !getenv("SKEIN_GGML_PROBE_FAIL")) {
		int fd = open(file.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
		if (fd >= 0) {   /* (one write of one line, O_APPEND: whole lines whoever else appends) */
			std::string l = key + "\t" + std::to_string(prec) + "\t" + std::to_string(rows) + "\n";
			if (write(fd, l.data(), l.size()) < 0) {}
			close(fd);
		}
	}
	return true;
}

/* the bytes of a weight made on the host: not zeroed first (gigabytes; every byte is written) */
template <class T> struct NoInit : std::allocator<T> {
	template <class U> struct rebind { using other = NoInit<U>; };
	template <class U, class... A> void construct(U *p, A &&...a) { if constexpr (sizeof...(A) == 0) ::new ((void *)p) U; else ::new ((void *)p) U(std::forward<A>(a)...); }
};
using HostBytes = std::vector<uint8_t, NoInit<uint8_t>>;
/* a product's Float16 weight that cuBLAS copies to Float32 (ggml-cuda, more than 16 rows): at most this much at a time (Tr::matmul) */
constexpr size_t split_bytes = (size_t)256 << 20;
/* how a weight made on the host is written: run when it is uploaded, one weight at a time, so that the host holds one such weight at most (a 4-bit
 * 27B made dense held 59 GB of them at once, round 37). Empty: nothing to write (another plan made it, or the plan is only checked) */
using HostFill = std::function<void(uint8_t *)>;

#include "par_for.h"

/* (widen round 4) weights written to a device through pinned staging memory: each piece copied into one of four 64 MiB slots of the device's
 * pinned host buffer (ggml_backend_dev_host_buffer_type(): cudaMallocHost on CUDA, pinned host-visible memory on Vulkan) by up to 16
 * threads, then sent by an asynchronous copy on a backend of its own (its own stream: the compute backend is not shared across threads),
 * while the next piece is staged. A slot is used again after its copy's event. Before: one synchronous copy at a time from pageable memory
 * (the mapped file), 1.3 GB/s for the 27B's 17.8 GiB on a PCIe 3 x16 link. A device without a pinned buffer type or events (ggml-cpu,
 * unified memory) writes as before. One upload at a time per device (the slots are the device's). */
struct Uploader {
	static constexpr int SLOTS = 4;
	static constexpr size_t SLOT = (size_t)64 << 20;
	ggml_backend_t be = nullptr;
	ggml_backend_buffer_t buf = nullptr;
	uint8_t *base = nullptr;
	ggml_backend_event_t ev[SLOTS] = {};
	bool busy[SLOTS] = {};
	int next = 0;
	std::mutex mu;
	bool ok = false;
	double staged_s = 0, waited_s = 0, sent_s = 0;   /* (SKEIN_TIMING: per upload) */
	size_t bytes = 0;
};

/* the devices' uploaders (never destroyed as statics: their backends, events and pinned memory are not freed at exit, after the drivers may have
 * gone; g_shutdown() frees them while the devices are there: ggml 1.0's ggml-vulkan frees what its device still holds when its instance is destroyed
 * at exit, and the pinned staging buffer held there crashed every process that had uploaded to ggml-vulkan on the way out) */
static auto &ups = *new std::map<int, std::unique_ptr<Uploader>>;
static std::mutex ups_mu;

/* the device's uploader, made at its first use (null: the device writes directly) */
static Uploader *uploader_of(int d)
{
	std::lock_guard<std::mutex> lk(ups_mu);
	auto it = ups.find(d);
	if (it != ups.end()) return it->second->ok ? it->second.get() : nullptr;
	auto u = std::make_unique<Uploader>();
	ggml_backend_dev_t dv = devs[d].dev;
	ggml_backend_buffer_type_t hb = devs[d].unified ? nullptr : ggml_backend_dev_host_buffer_type(dv);
	if (hb && (u->be = ggml_backend_dev_init(dv, nullptr))) {
		u->buf = ggml_backend_buft_alloc_buffer(hb, Uploader::SLOTS * Uploader::SLOT);
		u->base = u->buf ? (uint8_t *)ggml_backend_buffer_get_base(u->buf) : nullptr;
		bool evs = true;
		for (int k = 0; k < Uploader::SLOTS; k++) evs = evs && (u->ev[k] = ggml_backend_event_new(dv)) != nullptr;
		u->ok = u->base && evs;
		if (!u->ok) {   /* (what was made is let go: the device writes directly) */
			for (int k = 0; k < Uploader::SLOTS; k++) if (u->ev[k]) ggml_backend_event_free(u->ev[k]);
			if (u->buf) ggml_backend_buffer_free(u->buf);
			ggml_backend_free(u->be);
			u->be = nullptr; u->buf = nullptr;
		}
	}
	Uploader *r = u->ok ? u.get() : nullptr;
	ups[d] = std::move(u);
	return r;
}

/* the copies of one batch of weights to a device (a plan's, or memory brought back): put() each, finish() before they are read */
struct Upload {
	Uploader *u;
	std::unique_lock<std::mutex> lk;
	explicit Upload(int d) : u(d >= 0 ? uploader_of(d) : nullptr) { if (u) lk = std::unique_lock<std::mutex>(u->mu); }
	Upload(const Upload &) = delete;
	~Upload() { finish(); }
	void put(ggml_tensor *t, const void *src, size_t off, size_t n)
	{
		if (!u) { ggml_backend_tensor_set(t, src, off, n); return; }
		for (size_t k; n; n -= k, src = (const uint8_t *)src + k, off += k) {
			k = std::min(n, Uploader::SLOT);
			const int s = u->next;
			u->next = (s + 1) % Uploader::SLOTS;
			auto c0 = std::chrono::steady_clock::now();
			if (u->busy[s]) { ggml_backend_event_synchronize(u->ev[s]); u->busy[s] = false; }
			auto c1 = std::chrono::steady_clock::now();
			uint8_t *dst = u->base + (size_t)s * Uploader::SLOT;
			const uint8_t *from = (const uint8_t *)src;
			par_for((int64_t)k, (int64_t)1 << 20, [&](int64_t lo, int64_t hi) { memcpy(dst + lo, from + lo, (size_t)(hi - lo)); });
			auto c2 = std::chrono::steady_clock::now();
			ggml_backend_tensor_set_async(u->be, t, dst, off, k);
			ggml_backend_event_record(u->ev[s], u->be);
			u->busy[s] = true;
			auto c3 = std::chrono::steady_clock::now();
			u->waited_s += std::chrono::duration<double>(c1 - c0).count();
			u->staged_s += std::chrono::duration<double>(c2 - c1).count();
			u->sent_s += std::chrono::duration<double>(c3 - c2).count();
			u->bytes += k;
		}
	}
	void finish()
	{
		if (!u) return;
		auto c0 = std::chrono::steady_clock::now();
		ggml_backend_synchronize(u->be);
		u->waited_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
		for (bool &b : u->busy) b = false;
	}
	/* (SKEIN_TIMING) where the upload's time went: copying into the slots, queueing the copies, waiting for slots and the end */
	void report()
	{
		if (!u) { fprintf(stderr, "[timing] ggml: upload: written directly (no pinned staging on this device)\n"); return; }
		fprintf(stderr, "[timing] ggml: upload through pinned staging: %.1f MiB, staged %.2f s, queued %.2f s, waited %.2f s\n", u->bytes / 1048576.0, u->staged_s, u->sent_s, u->waited_s);
		u->bytes = 0; u->staged_s = u->sent_s = u->waited_s = 0;
	}
};

/* (compiler round 11) a device tensor's bytes into host memory through the same pinned slots: each 64 MiB piece is copied to a slot by an
 * asynchronous copy on the uploader's backend while the piece before it is copied out of its slot into `dst` by the host's threads. Before: one
 * synchronous copy into pageable (and mostly untouched) memory, which the driver bounces and faults in on one thread: 1.2 GB/s from an RTX 3090
 * against 6.8 GB/s to it; every result fetched and every hand-over of a split plan paid it. False: not done (no pinned staging on the device, or
 * fewer bytes than STAGED_GET_MIN, where the direct copy is as fast: measured on ggml-cuda and ggml-vulkan at 0.25 to 622 MB) */
static constexpr size_t STAGED_GET_MIN = (size_t)1 << 20;
static bool staged_get(int d, const ggml_tensor *t, void *dst, size_t off, size_t n)
{
	if (n < STAGED_GET_MIN) return false;
	Uploader *u = d >= 0 ? uploader_of(d) : nullptr;
	if (!u) return false;
	std::lock_guard<std::mutex> lk(u->mu);
	const size_t off0 = off;
	uint8_t *to[Uploader::SLOTS] = {};
	size_t len[Uploader::SLOTS] = {};
	auto out = [&](int s) {
		ggml_backend_event_synchronize(u->ev[s]);
		const uint8_t *from = u->base + (size_t)s * Uploader::SLOT;
		uint8_t *o = to[s];
		par_for((int64_t)len[s], (int64_t)1 << 20, [&](int64_t lo, int64_t hi) { memcpy(o + lo, from + lo, (size_t)(hi - lo)); });
		to[s] = nullptr;
	};
	int s = 0;
	for (size_t k; n; n -= k, dst = (uint8_t *)dst + k, off += k, s = (s + 1) % Uploader::SLOTS) {
		k = std::min(n, Uploader::SLOT);
		if (to[s]) out(s);
		ggml_backend_tensor_get_async(u->be, t, u->base + (size_t)s * Uploader::SLOT, off, k);
		ggml_backend_event_record(u->ev[s], u->be);
		to[s] = (uint8_t *)dst; len[s] = k;
	}
	for (int i = 0; i < Uploader::SLOTS; i++, s = (s + 1) % Uploader::SLOTS) if (to[s]) out(s);
	if (getenv("SKEIN_TIMING")) fprintf(stderr, "[timing] ggml: %zu bytes read from %s through pinned staging\n", off - off0, devs[d].name.c_str());
	return true;
}

/* the same on the host: m matrices of d x d values of es bytes (Float32; round 93: Float16 states too) */
void heads_transpose_host(void *x, int64_t d, int64_t m, size_t es)
{
	auto go = [&](auto *p) {
		for (int64_t h = 0; h < m; h++) {
			auto *a = p + h * d * d;
			for (int64_t i = 0; i < d; i++) for (int64_t j = i + 1; j < d; j++) std::swap(a[i * d + j], a[j * d + i]);
		}
	};
	if (es == 2) go((uint16_t *)x); else go((float *)x);
}

/* every trailing d x d matrix of t (Float32, [d, d, ...] in ggml's order, in device memory) transposed in place: the layout of a delta-rule
 * state changed where it crosses the boundary of the plans that keep it in ggml's order (once, not per step) */
void heads_transpose(ggml_tensor *t, int dev)
{
	ggml_init_params ip = { 8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true };
	ggml_context *c = ggml_init(ip);
	ggml_tensor *o = ggml_cont(c, ggml_transpose(c, t));
	ggml_cgraph *gf = ggml_new_graph_custom(c, 8, false);
	ggml_build_forward_expand(gf, o);
	ggml_backend_t be = backend_of(dev);   /* (a plan's state: its device started) */
	ggml_gallocr_t ga = be ? ggml_gallocr_new(ggml_backend_get_default_buffer_type(be)) : nullptr;
	bool ok = ga && ggml_gallocr_alloc_graph(ga, gf) && ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
	if (ok) ggml_backend_tensor_copy(o, t);
	else fprintf(stderr, "ggml plugin: a state could not be turned around (%s)\n", devs[dev].name.c_str());
	ggml_gallocr_free(ga);
	ggml_free(c);
}

int dev_by_name(const char *name)
{
	for (size_t i = 0; i < devs.size(); i++) if (devs[i].name == name) return (int)i;
	return -1;
}

/* ---- dtypes ---- */

/* the dtype a value is held as: integers (Int64 positions and token ids, the narrow ones, the packed ones) as Int32, Bool as Float32 0 and 1, Float64
 * (only where that is exact: Tr::f64_ok) as Float32. Converted where values cross into and out of ggml memory (inputs, results, transfers, weights) */
int held(int dt)
{
	switch (dt) {
	case SK_INT64: case SK_INT8: case SK_UINT8: case SK_INT16: case SK_UINT16: case SK_INT4: case SK_UINT4: case SK_INT2: case SK_UINT2: return SK_INT32;
	case SK_BOOL: case SK_FLOAT64: return SK_FLOAT32;
	}
	return dt;
}

/* n elements of dtype dt from src into dst in the held dtype (to_held), or back; rows of `row` elements (the packed dtypes start every row on a byte) */
void convert_rows(int from, const uint8_t *src, int to, uint8_t *dst, int64_t n, int64_t row)
{
	if (row <= 0 || n % row) row = n ? n : 1;
	uint64_t sb = sk_dtype_bytes((sk_dtype)from, row), db = sk_dtype_bytes((sk_dtype)to, row);
	for (int64_t r = 0; r < n / row; r++) sk_convert((sk_dtype)from, src + r * sb, 1, (sk_dtype)to, dst + r * db, 1, row);
}
void to_held(int dt, const void *src, void *dst, int64_t n, int64_t row) { convert_rows(dt, (const uint8_t *)src, held(dt), (uint8_t *)dst, n, row); }
void from_held(int dt, const void *src, void *dst, int64_t n, int64_t row) { convert_rows(held(dt), (const uint8_t *)src, dt, (uint8_t *)dst, n, row); }

ggml_type gtype(int dt)
{
	switch (held(dt)) {
	case SK_FLOAT32: return GGML_TYPE_F32;
	case SK_FLOAT16: return GGML_TYPE_F16;
	case SK_BFLOAT16: return GGML_TYPE_BF16;
	case SK_INT32: return GGML_TYPE_I32;
	case SK_Q4_0: return GGML_TYPE_Q4_0;
	case SK_Q4_1: return GGML_TYPE_Q4_1;
	case SK_Q5_0: return GGML_TYPE_Q5_0;
	case SK_Q8_0: return GGML_TYPE_Q8_0;
	case SK_Q4_K: return GGML_TYPE_Q4_K;
	case SK_Q5_K: return GGML_TYPE_Q5_K;
	case SK_Q6_K: return GGML_TYPE_Q6_K;
	case SK_MXFP4: return GGML_TYPE_MXFP4;
	case SK_NVFP4: return GGML_TYPE_NVFP4;
#ifdef SKEIN_GGML_HAS_Q2_0
	case SK_Q2_0: return GGML_TYPE_Q2_0;
	case SK_Q1_0: return GGML_TYPE_Q1_0;
#endif
	case SK_IQ4_NL: return GGML_TYPE_IQ4_NL;
	case SK_IQ4_XS: return GGML_TYPE_IQ4_XS;
	case SK_IQ3_S: return GGML_TYPE_IQ3_S;
	}
	return GGML_TYPE_COUNT;
}
bool is_floatish(int dt) { return dt == SK_FLOAT32 || dt == SK_FLOAT16 || dt == SK_BFLOAT16; }

/* ---- device tensors (DLPack over ggml memory) ---- */

struct GuardBox;
struct GT {
	uint64_t owner = 0;   /* (the project of the run that wrote it, with box) */
	std::weak_ptr<GuardBox> box;   /* (a result of a deferred run of a guarded plan: where that run's error is kept for whoever reads it) */
	DLManagedTensorVersioned m;
	int64_t shape[SK_MAX_NDIM], strides[SK_MAX_NDIM];
	ggml_context *ctx = nullptr;
	ggml_tensor *t = nullptr;
	ggml_backend_buffer_t buf = nullptr;
	int dev = -1;
	int dt = -1;      /* its dtype; the ggml tensor holds held(dt) */
	int layout = 0;   /* LAYOUT_HEADS_T: a [.., d, d] state held with each d x d matrix transposed (ggml_gated_delta_net's order); 0: as its shape says */
	bool away = false;              /* moved to host memory (g_tensor_reside(), a project's idle state): its bytes in `kept`, no device buffer; the next */
	std::vector<uint8_t> kept;      /* use of it (gt_of()) brings it back */
	/* (round 96) a run whose results all stay on the device returns once its work is queued (run_plan(), defer): the tensors it reads and writes
	 * hold its event, and whatever touches them outside the device's queue (a read or write from the host, a copy, freeing them) waits for that
	 * event first (gt_wait()); the device's own later runs are queued after it anyway */
	std::shared_ptr<struct GEv> ev, ev_r;   /* (the last deferred run that writes it; one that only reads it: a host read waits for the first, a write for both) */
	/* (round 96) the values a run wrote here lie in [rlo, rhi] (what the plan proves of its output: libskein's ranges, the argmax rule), so that a
	 * later run that takes rows by them need not read them back to check them (which would wait for the run that writes them) */
	bool ranged = false;
	int64_t rlo = 0, rhi = 0;
	/* (0.1.0-beta1) its bytes fetched to the host once (param_bytes()), for a plan that reads a captured tensor on the host (a weight it converts,
	 * indices it checks): results stay on the device that computed them, and a later graph may capture one. Only while nothing wrote it */
	std::shared_ptr<std::vector<uint8_t>> host;
	uint64_t serial = 0;    /* (never reused, as its address is: what names a weight converted from its host copy) */
	uint64_t wver = 0;      /* (0.1.0-beta2) its writes so far (gt_written()): a plan that copied it as a weight copies it again when this moved */
	int pins = 0;          /* (cleanup 10) plans that read it in place as a weight: its memory outlives its owner's release (dead) until they are gone */
	bool dead = false;      /* its owner let go while pinned: no longer found (gt_live), freed by the last gt_unpin() */
	bool zero = false;      /* (ternary round 2) its values are zeros, as a plan's constant output wrote them (a Generator's states reset): in either layout, so a
	                         * plan that reads it in another one takes it without turning it around (48 transposes, 96 stream synchronisations a
	                         * prefill of the 27B). Any other write clears it (gt_written()) */
		bool written = false;   /* written after it was made (a run into it, a copy): its values change, so no plan reads them on the host (param_bytes()) */
};
static inline void gt_written(GT *g) { if (g) { g->written = true; g->wver++; g->zero = false; g->ranged = false; } }   /* (compiler 4: and its range unknown; a run's result sets it again, set_range()) */
   /* (its host copy stays while it lives: plans and weight caches name it by address) */
/* (cleanup 11) the weights a plan makes on the host from a device tensor's host copy (transposed, converted, dequantised: param_bytes()) are baked:
 * what a write to the tensor afterwards changes, they must be made again. While a plan is translated, param_bytes() notes the device tensors it
 * read (tl_bake_srcs); host_weight() names them as the sources of the weight it makes next, and keeps the fill that made it (bake_reg, by the
 * weight's cache key: a plan that shares the weight finds it too). A run refills every baked weight whose source was written since (refresh_baked()) */
thread_local std::vector<GT *> tl_bake_srcs;
struct BakeEntry { std::vector<GT *> srcs; HostFill fill; };
std::mutex bake_mu;
std::map<std::string, BakeEntry> bake_reg;
std::atomic<uint64_t> bake_fills{0};   /* the weights refilled so far (a test counts them: Skein\ggml\... no: plan_info) */
struct GuardBox;
struct GEv { ggml_backend_event_t e = nullptr; std::weak_ptr<GuardBox> box; ~GEv() { if (e) ggml_backend_event_free(e); } };
void box_synced(const std::shared_ptr<GEv> &e);   /* (a run's event was waited for: its guard flags, and those of the runs before it, are read) */
void gt_wait_w(GT *g) { if (g && g->ev) { std::shared_ptr<GEv> e = std::move(g->ev); ggml_backend_event_synchronize(e->e); box_synced(e); } }   /* (before reading it) */
void gt_wait(GT *g) { gt_wait_w(g); if (g && g->ev_r) { std::shared_ptr<GEv> e = std::move(g->ev_r); ggml_backend_event_synchronize(e->e); box_synced(e); } }
/* the guard flags of the deferred runs of a plan: a tensor of its own on the device for each run (the plan's is written by the next one), with the run's event. They are read when the
 * event has happened and a later run of the plan, a wait for a result of a deferred run, or the plan's end comes: an index out of range is an error then, naming the run. A wait
 * keeps the error in the plan's box (GuardBox::errors, by the project whose run it was); the plan's next run, or the read of one of its results, raises it (box_raise()): another plan's, another project's calls
 * never do. A plan freed with one unread is a warning. An error on the device is never lost */
#ifdef SKEIN_GGML_CUDA_KERNELS
extern "C" bool skein_event_done(ggml_backend_event_t e);
#endif
uint64_t cur_owner();   /* (the project the call being made belongs to: host->run_owner(), 0 where libskein gives none) */
struct GuardBox {
	struct Item { GT *g; std::shared_ptr<GEv> ev; uint64_t run; uint64_t owner; };
	std::mutex mu;
	std::deque<Item> items;
	std::vector<std::pair<size_t, bool>> what;   /* (per flag: the guarded use it is of, and whether it is that use's count) */
	std::vector<std::string> msgs;               /* (per guarded use) */
	int64_t nel = 0;
	struct Err { std::string msg; bool modulo; };
	std::map<uint64_t, Err> errors;   /* (by the project whose run it was: found by a wait, not yet raised; the next call of that project's, or the read of one of its results, raises it) */
};
/* raise the error of owner that a wait found, once. Another project's calls never see it (a plan is shared by the projects that run one graph) */
sk_status box_raise(const std::shared_ptr<GuardBox> &b, uint64_t owner)
{
	if (!b) return SK_OK;
	GuardBox::Err e;
	{
		std::lock_guard<std::mutex> l(b->mu);
		auto it = b->errors.find(owner);
		if (it == b->errors.end()) return SK_OK;
		e = std::move(it->second);
		b->errors.erase(it);
	}
	return e.modulo ? fail(SK_E_VALUE, "%s", SK_MSG_MODULO_BY_ZERO) : fail(SK_E_VALUE, "%s", e.msg.c_str());
}
/* the flags of the runs whose event has happened (all: the others too, waited for; at most 16 are kept) read: an index out of range is the error of the project whose run it was (the first of each) */
void box_check(GuardBox &b, bool all)
{
	/* (the items are taken under the lock and read outside it: freeing a guard tensor takes the plugin's tensor lock, which another thread may hold while it
	 * wants this one (a run waiting on a result): reading under b.mu was a deadlock between the waiter thread and a run) */
	std::vector<GuardBox::Item> take;
	{
		std::lock_guard<std::mutex> l(b.mu);
		while (!b.items.empty()) {
			GuardBox::Item &it = b.items.front();
#ifdef SKEIN_GGML_CUDA_KERNELS
			const bool done = !it.ev || !it.ev->e || skein_event_done(it.ev->e);
#else
			const bool done = true;
#endif
			if (!all && b.items.size() <= 16 && !done) break;
			take.push_back(std::move(it));
			b.items.pop_front();
		}
	}
	for (GuardBox::Item &gd : take) {
		if (gd.ev && gd.ev->e) ggml_backend_event_synchronize(gd.ev->e);
		std::vector<float> nb((size_t)b.nel);
		ggml_backend_tensor_get(gd.g->t, nb.data(), 0, nb.size() * sizeof(float));
		gd.g->m.deleter(&gd.g->m);
		for (size_t k = 0; k < nb.size(); k++) if (nb[k] != 0) {
			const size_t use = b.what[k].first;
			double n = 0;
			for (size_t q = k; q < nb.size() && b.what[q].first == use; q++) n += b.what[q].second ? nb[q] : nb[q] != 0;
			GuardBox::Err e;
			if (b.msgs[use] == SK_MSG_MODULO_BY_ZERO) e = { SK_MSG_MODULO_BY_ZERO, true };
			else {
				char m[600];
				snprintf(m, sizeof m, "%s (%.0f of them); the results of run %llu of this plan (a deferred run, reported when it was next waited for or at a later run of the plan) are not valid", b.msgs[use].c_str(), n, (unsigned long long)gd.run);
				e = { m, false };
			}
			std::lock_guard<std::mutex> l(b.mu);
			b.errors.emplace(gd.owner, std::move(e));   /* (the first of each project's) */
			break;
		}
	}
}
uint64_t cur_owner() { return host && host->struct_size >= offsetof(sk_host_api, run_owner) + sizeof host->run_owner && host->run_owner ? host->run_owner() : 0; }
void box_synced(const std::shared_ptr<GEv> &e)
{
	std::shared_ptr<GuardBox> b = e ? e->box.lock() : nullptr;
	if (b) box_check(*b, false);
}
enum { LAYOUT_PLAIN = 0, LAYOUT_HEADS_T = 1 };

/* the live device tensors: a DLPack tensor of ggml memory has the GT as its data pointer (ggml's device addresses are not unique across buffers), so a
 * view of it that another library made (Buffers wraps it in its own DLPack tensor) still finds it */
std::mutex gt_mu;
std::set<const void *> gt_live;

/* the buffers of freed device tensors, for the next tensor of the same size on the same device (results of every run: an allocation on Vulkan
 * costs far more than the run of a small graph); at most POOL_MAX bytes */
constexpr size_t POOL_MAX = (size_t)256 << 20;
std::multimap<std::pair<int, size_t>, ggml_backend_buffer_t> pool;
size_t pooled = 0;

/* the memory of g and g itself (its owner let go, and no plan reads it in place any more) */
void gt_destroy(GT *g)
{
	{
		std::lock_guard<std::mutex> lk(gt_mu);
		gt_live.erase(g);
		{ std::lock_guard<std::mutex> bk(bake_mu); for (auto it = bake_reg.begin(); it != bake_reg.end();) { auto &v = it->second.srcs; if (std::find(v.begin(), v.end(), g) != v.end()) it = bake_reg.erase(it); else ++it; } }
		size_t sz = g->buf ? ggml_backend_buffer_get_size(g->buf) : 0;
		if (g->buf && pooled + sz <= POOL_MAX) { pool.insert({ { g->dev, sz }, g->buf }); pooled += sz; g->buf = nullptr; }
	}
	if (g->buf) ggml_backend_buffer_free(g->buf);
	if (g->ctx) ggml_free(g->ctx);
	delete g;
}

void gt_deleter(DLManagedTensorVersioned *m)
{
	std::lock_guard<std::recursive_mutex> lk(g_mu);
	GT *g = (GT *)m->manager_ctx;
	gt_wait(g);   /* (a run in flight reads or writes it) */
	if (g->pins > 0) {   /* (cleanup 10) a plan reads it in place as a weight: the memory stays until the plan goes (gt_unpin()); no tensor finds it any more */
		g->dead = true;
		std::lock_guard<std::mutex> lk2(gt_mu);
		gt_live.erase(g);
		return;
	}
	gt_destroy(g);
}

/* a plan that read g in place goes: the last one frees what its owner let go of */
void gt_unpin(GT *g)
{
	std::lock_guard<std::recursive_mutex> lk(g_mu);
	if (--g->pins == 0 && g->dead) { gt_wait(g); gt_destroy(g); }
}

bool contiguous(const DLTensor &t);
/* the same memory: the same buffer and address (a device buffer's addresses are offsets from a base that every buffer of ggml-vulkan shares,
 * 0x1000: two tensors of two buffers can have the same address) */
/* a result into a tensor of its own: a device copy when the two have one layout, else (the same bytes in another shape: a reshaped result) through the host */
void copy_any_layout(ggml_tensor *src, ggml_tensor *dst)
{
	if (src->type == dst->type && ggml_are_same_shape(src, dst) && ggml_are_same_stride(src, dst)) { ggml_backend_tensor_copy(src, dst); return; }
	std::vector<uint8_t> b(ggml_nbytes(src));
	ggml_backend_tensor_get(src, b.data(), 0, b.size());
	ggml_backend_tensor_set(dst, b.data(), 0, std::min(b.size(), ggml_nbytes(dst)));
}

bool same_memory(const ggml_tensor *a, const ggml_tensor *b)
{
	const ggml_tensor *ra = a && a->view_src ? a->view_src : a, *rb = b && b->view_src ? b->view_src : b;
	return a && b && a->data == b->data && ra->buffer == rb->buffer;
}
/* the device tensor of m: its own, or one that m views whole (any shape of the same bytes) */
bool gt_home(GT *g);
GT *gt_of_(const DLManagedTensorVersioned *m);
int64_t numel(const DLTensor &t);
/* the device tensor of m (null: m is not one), brought back to its device when a project moved it to host memory */
GT *gt_of(const DLManagedTensorVersioned *m)
{
	GT *g = gt_of_(m);
	if (g && g->away) gt_home(g);
	return g;
}
GT *gt_of_(const DLManagedTensorVersioned *m)
{
	if (!m) return nullptr;
	if (m->deleter == gt_deleter) return (GT *)m->manager_ctx;
	const DLTensor &d = m->dl_tensor;
	if (d.device.device_type != kDLExtDev || d.device.device_id < DEV_BASE || d.byte_offset || !contiguous(d)) return nullptr;
	{ std::lock_guard<std::mutex> lk(gt_mu); if (!gt_live.count(d.data)) return nullptr; }
	GT *g = (GT *)d.data;
	int64_t n = 1;
	for (int i = 0; i < d.ndim; i++) n *= d.shape[i];
	return n == ggml_nelements(g->t) && d.dtype.bits == g->m.dl_tensor.dtype.bits && d.dtype.code == g->m.dl_tensor.dtype.code ? g : nullptr;
}

/* (round 103) m a contiguous view of part of a device tensor of the plugin's, in its dtype (a pipeline's piece of a call: its rows), plainly laid
 * out with one element a block: that tensor, *first its first element */
GT *gt_view_of(const DLManagedTensorVersioned *m, int64_t *first)
{
	if (!m) return nullptr;
	const DLTensor &d = m->dl_tensor;
	size_t es = (size_t)d.dtype.bits / 8;
	if (d.device.device_type != kDLExtDev || d.device.device_id < DEV_BASE || !contiguous(d) || es == 0 || d.dtype.bits % 8 || d.byte_offset % es) return nullptr;
	{ std::lock_guard<std::mutex> lk(gt_mu); if (!gt_live.count(d.data)) return nullptr; }
	GT *g = (GT *)d.data;
	if (g->away) gt_home(g);
	if (g->layout != LAYOUT_PLAIN || ggml_blck_size(g->t->type) != 1 || !ggml_is_contiguous(g->t) || d.dtype.bits != g->m.dl_tensor.dtype.bits || d.dtype.code != g->m.dl_tensor.dtype.code
		|| (int64_t)(d.byte_offset / es) + numel(d) > ggml_nelements(g->t)) return nullptr;
	*first = (int64_t)(d.byte_offset / es);
	return g;
}

/* a new device tensor of dtype dt (ggml type gt) and shape; the ggml tensor has the reversed shape */
/* the strides (in elements) of a tensor of dtype dt as the plugin lays its host bytes out (convert_rows(): the packed integers start every row on a
 * byte, a row of 3 Int4 takes 2 bytes, 4 elements); C order otherwise. Returns the bytes */
uint64_t packed_strides(int dt, int nd, const int64_t *shape, int64_t *strides)
{
	const int per = dt == SK_INT4 || dt == SK_UINT4 ? 2 : dt == SK_INT2 || dt == SK_UINT2 ? 4 : 1;   /* (elements per byte) */
	int64_t acc = 1;
	for (int i = nd - 1; i >= 0; i--) {
		strides[i] = acc;
		acc *= i == nd - 1 && per > 1 ? (shape[i] + per - 1) / per * per : shape[i];
	}
	return per > 1 ? (uint64_t)(acc / per) : sk_dtype_bytes((sk_dtype)dt, acc);
}

GT *gt_new(int d, int dt, int nd, const int64_t *shape)
{
	if (nd > SK_MAX_NDIM) return nullptr;
	if (dev_start(d) != SK_OK) return nullptr;   /* (compiler 4: a device that did not start holds no buffer) */
	GT *g = new GT();
	static std::atomic<uint64_t> serials{0};
	g->serial = ++serials;
	ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, true };
	int64_t ne[4] = { 1, 1, 1, 1 };
	for (int i = 0; i < nd; i++) if (nd - 1 - i < 4) ne[nd - 1 - i] = shape[i];
	for (int i = 0; i < nd - 4; i++) ne[3] *= shape[i];   /* (more than 4: the outermost merged, as values are held) */
	g->ctx = ggml_init(ip);
	g->t = ggml_new_tensor(g->ctx, gtype(dt), 4, ne);
	ggml_backend_buffer_type_t bt = ggml_backend_get_default_buffer_type(backend_of(d));
	size_t sz = ggml_backend_buft_get_alloc_size(bt, g->t);
	{
		std::lock_guard<std::mutex> lk(gt_mu);
		auto it = pool.find({ d, sz });
		if (it != pool.end()) { g->buf = it->second; pooled -= sz; pool.erase(it); }
	}
	if (!g->buf) g->buf = ggml_backend_buft_alloc_buffer(bt, sz);
	if (!g->buf || ggml_backend_tensor_alloc(g->buf, g->t, ggml_backend_buffer_get_base(g->buf)) != GGML_STATUS_SUCCESS) { if (g->buf) ggml_backend_buffer_free(g->buf); ggml_free(g->ctx); delete g; return nullptr; }
	g->dev = d;
	memset(&g->m, 0, sizeof g->m);
	g->m.version.major = DLPACK_MAJOR_VERSION;
	g->m.version.minor = DLPACK_MINOR_VERSION;
	g->m.manager_ctx = g;
	g->m.deleter = gt_deleter;
	g->m.dl_tensor.data = g;
	{ std::lock_guard<std::mutex> lk(gt_mu); gt_live.insert(g); }
	g->m.dl_tensor.device = { kDLExtDev, DEV_BASE + d };
	g->m.dl_tensor.ndim = nd;
	sk_dtype_to_dlpack((sk_dtype)dt, &g->m.dl_tensor.dtype);   /* (held(dt): the transfers convert) */
	g->dt = dt;
	for (int i = nd - 1; i >= 0; i--) g->shape[i] = shape[i];
	packed_strides(dt, nd, shape, g->strides);   /* (0.1.0-beta2: the packed integers' rows padded to a byte, as their host bytes are; C order else) */
	g->m.dl_tensor.shape = g->shape;
	g->m.dl_tensor.strides = g->strides;
	return g;
}

/* a device tensor a project moved to host memory back on its device: a new buffer, its bytes written there (false: no device memory for it) */
bool gt_home(GT *g)
{
	std::lock_guard<std::recursive_mutex> lk(g_mu);
	if (!g->away) return true;
	if (dev_start(g->dev) != SK_OK) return false;
	ggml_backend_buffer_type_t bt = ggml_backend_get_default_buffer_type(backend_of(g->dev));
	size_t sz = ggml_backend_buft_get_alloc_size(bt, g->t);
	ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(bt, sz);
	if (!b) return false;
	if (ggml_backend_tensor_alloc(b, g->t, ggml_backend_buffer_get_base(b)) != GGML_STATUS_SUCCESS) { ggml_backend_buffer_free(b); return false; }
	g->buf = b;
	ggml_backend_tensor_set(g->t, g->kept.data(), 0, g->kept.size());
	g->away = false;
	std::vector<uint8_t>().swap(g->kept);
	return true;
}

/* projects (step 7): a device tensor (its DLPack data pointer: the GT) moved to host memory and its device buffer freed, or brought back.
 * *bytes: what moved. SK_E_UNSUPPORTED: not a device tensor of this plugin, or one whose memory is the host's already */
/* (round 96) tensor_ready: a pipe written when the run that last wrote the tensor is done (one thread waits for the events, in order) */
struct ReadyQ { std::mutex mu; std::condition_variable cv; std::deque<std::pair<std::shared_ptr<GEv>, int>> q; bool started = false; };
ReadyQ &ready_q = *new ReadyQ;   /* (never destroyed: its thread waits on cv until the process ends; a static's destructor at exit hung the exit) */
sk_status g_tensor_ready(void *, const void *data, int64_t *fd)
{
	*fd = -1;
	{ std::lock_guard<std::mutex> lk(gt_mu); if (!gt_live.count(data)) return SK_E_UNSUPPORTED; }
	std::shared_ptr<GEv> ev;
	{ std::lock_guard<std::recursive_mutex> lk(g_mu); ev = ((GT *)data)->ev; }
	if (!ev) return SK_OK;
	int pp[2];
	if (pipe(pp) != 0) return SK_OK;   /* (no waitable: the read waits) */
	for (int q = 0; q < 2; q++) { fcntl(pp[q], F_SETFL, fcntl(pp[q], F_GETFL) | O_NONBLOCK); fcntl(pp[q], F_SETFD, FD_CLOEXEC); }
	int e = pp[0], mine = pp[1];
	std::lock_guard<std::mutex> lk(ready_q.mu);
	if (!ready_q.started) {
		ready_q.started = true;
		std::thread([] {
			for (;;) {
				std::pair<std::shared_ptr<GEv>, int> w;
				{ std::unique_lock<std::mutex> l(ready_q.mu); ready_q.cv.wait(l, [] { return !ready_q.q.empty(); }); w = std::move(ready_q.q.front()); ready_q.q.pop_front(); }
				ggml_backend_event_synchronize(w.first->e);
				box_synced(w.first);   /* (a deferred run's error: told to the next call) */
				char one = 'x'; ssize_t r = write(w.second, &one, 1); (void)r;
				close(w.second);
			}
		}).detach();
	}
	ready_q.q.push_back({ ev, mine });
	ready_q.cv.notify_one();
	*fd = e;
	return SK_OK;
}

sk_status g_tensor_reside(void *, const void *data, int where, uint64_t *bytes)
{
	if (bytes) *bytes = 0;
	{ std::lock_guard<std::mutex> lk(gt_mu); if (!gt_live.count(data)) return SK_E_UNSUPPORTED; }
	GT *g = (GT *)data;
	if (g->dev < 0 || g->dev >= (int)devs.size() || devs[g->dev].unified) return SK_E_UNSUPPORTED;
	DevLock dl(g->dev);
	std::lock_guard<std::recursive_mutex> lk(g_mu);
	gt_wait(g);
	if (g->pins > 0 && where != SK_RESIDE_DEVICE) return SK_OK;   /* (cleanup 10) a plan reads it in place as a weight: it stays on the device */
	if (where == SK_RESIDE_DEVICE) {
		size_t n = g->kept.size();
		if (!gt_home(g)) return fail(SK_E_OUT_OF_MEMORY, "ggml: no memory on %s to bring a state back (%zu bytes)", devs[g->dev].name.c_str(), n);
		if (bytes) *bytes = n;
		return SK_OK;
	}
	if (g->away) return SK_OK;
	g->kept.resize(ggml_nbytes(g->t));
	ggml_backend_tensor_get(g->t, g->kept.data(), 0, g->kept.size());
	ggml_backend_buffer_free(g->buf);
	g->buf = nullptr;
	g->t->data = nullptr;
	g->t->buffer = nullptr;
	g->away = true;
	if (bytes) *bytes = g->kept.size();
	return SK_OK;
}

/* a host array of dtype dt into the ggml tensor t that holds it (held(dt)), and back; rows of `row` elements */
void set_held(ggml_tensor *t, int dt, const void *src, int64_t row)
{
	if (held(dt) == dt) { ggml_backend_tensor_set(t, src, 0, ggml_nbytes(t)); return; }
#ifdef SKEIN_GGML_CUDA_KERNELS
	/* (compiler 4) narrow integers and Bool into ggml-cuda memory: their bytes uploaded and widened there (an image's, a packed board's: 4
	 * times the bytes over the bus, and the host's conversion, SkeinApp's chess boards 2.2 ms a step at 64 rows) */
	const int wk = dt == SK_UINT8 ? VIS_SRC_U8 : dt == SK_INT8 ? VIS_SRC_I8 : dt == SK_UINT16 ? VIS_SRC_U16 : dt == SK_INT16 ? VIS_SRC_I16 : dt == SK_BOOL ? VIS_SRC_BOOL : -1;
	if (wk >= 0 && t->buffer && !ggml_backend_buffer_is_host(t->buffer) && skein_vision_widen_set(t->data, src, ggml_nelements(t), wk)) return;
#endif
	std::vector<uint8_t> b(ggml_nbytes(t));
	to_held(dt, src, b.data(), ggml_nelements(t), row);
	ggml_backend_tensor_set(t, b.data(), 0, b.size());
}
void get_held(ggml_tensor *t, int dt, void *dst, int64_t row, int dev = -1)   /* dev: the tensor's device where the caller knows it (the pinned staging), or -1 */
{
	if (held(dt) == dt) { if (!staged_get(dev, t, dst, 0, ggml_nbytes(t))) ggml_backend_tensor_get(t, dst, 0, ggml_nbytes(t)); return; }
	std::vector<uint8_t> b(ggml_nbytes(t));
	if (!staged_get(dev, t, b.data(), 0, b.size())) ggml_backend_tensor_get(t, b.data(), 0, b.size());
	from_held(dt, b.data(), dst, ggml_nelements(t), row);
}
int64_t last_dim(const DLTensor &t) { return t.ndim ? t.shape[t.ndim - 1] : 1; }

/* (round 84) a run's copies between the host and the device queued on the device's backend, each without waiting: ggml orders a backend's
 * asynchronous copies and computations (its scheduler relies on it), so the uploads go before the graph and the reads after it, and one
 * synchronize() ends them. Before, every copy waited for the device: Qwen3.5-0.8B's decode step made ten copies of 4 to 512 bytes, each
 * with its synchronize. Bytes it makes stay until the run's end (ggml-vulkan copies a host source into its staging memory when it submits);
 * a read into the host is done (converted from the type ggml holds it in, put in the host's order) at finish(). A tensor in memory of another
 * type than the backend's own (a host buffer) is copied as before */
struct Xfer {
	ggml_backend_t be;
	ggml_backend_buffer_type_t own;
	std::vector<std::vector<uint8_t>> keep;
	struct Read { ggml_tensor *t; int dt; void *dst; int64_t row; bool heads_t; size_t k; };   /* k: its bytes in keep, or SIZE_MAX: read into dst */
	std::vector<Read> reads;
	bool pending = false;
	int64_t nsets = 0;   /* the copies to the device made through set() */
	int64_t nreads = 0;   /* the copies from the device made through get_held() */
	/* (archs round 6) results that are views of one small device tensor (a coalesced run's per-call slices of a batched result: 8 rows' tokens) are read with one copy of the
	 * tensor, the rows then taken out of it */
	struct Slice { size_t k, off, n; void *dst; int dt; int64_t nel, row; bool conv; };
	std::vector<Slice> slices;
	std::map<const ggml_tensor *, size_t> groups;   /* the tensor read whole: its place in keep */
	explicit Xfer(ggml_backend_t b) : be(b), own(ggml_backend_get_default_buffer_type(b)) {}
	bool async(const ggml_tensor *t) const { const ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer; return buf && buf->buft == own; }
	void set(ggml_tensor *t, const void *src, size_t off, size_t n)   /* src valid until the run ends (a caller's input) */
	{
		if (!async(t)) { ggml_backend_tensor_set(t, src, off, n); return; }
		ggml_backend_tensor_set_async(be, t, src, off, n);
		pending = true;
		nsets++;
	}
	void set_bytes(ggml_tensor *t, std::vector<uint8_t> &&b, size_t off = 0)   /* bytes made here */
	{
		keep.push_back(std::move(b));
		set(t, keep.back().data(), off, keep.back().size());
	}
	template <class T> void set_vec(ggml_tensor *t, const std::vector<T> &v) { std::vector<uint8_t> b(v.size() * sizeof(T)); memcpy(b.data(), v.data(), b.size()); set_bytes(t, std::move(b)); }
	void set_held(ggml_tensor *t, int dt, const void *src, int64_t row)
	{
		if (held(dt) == dt) { set(t, src, 0, ggml_nbytes(t)); return; }
		std::vector<uint8_t> b(ggml_nbytes(t));
		to_held(dt, src, b.data(), ggml_nelements(t), row);
		set_bytes(t, std::move(b));
	}
	void get_held(ggml_tensor *t, int dt, void *dst, int64_t row, bool heads_t)
	{
		if (!heads_t && t->view_src && ggml_is_contiguous(t) && ggml_nbytes(t->view_src) <= 65536 && t->view_offs + ggml_nbytes(t) <= ggml_nbytes(t->view_src)) {
			const ggml_tensor *S = t->view_src;
			auto g = groups.find(S);
			if (g == groups.end()) {
				keep.emplace_back(ggml_nbytes(S));
				if (async(t)) ggml_backend_tensor_get_async(be, S, keep.back().data(), 0, ggml_nbytes(S)); else ggml_backend_tensor_get(S, keep.back().data(), 0, ggml_nbytes(S));
				nreads++;
				g = groups.emplace(S, keep.size() - 1).first;
			}
			slices.push_back({ g->second, (size_t)t->view_offs, ggml_nbytes(t), dst, dt, ggml_nelements(t), row, held(dt) != dt });
			if (async(t)) pending = true;
			return;
		}
		if (!async(t)) { nreads++; ::get_held(t, dt, dst, row); if (heads_t) heads_transpose_host(dst, t->ne[0], ggml_nelements(t) / (t->ne[0] * t->ne[0]), dt == SK_FLOAT16 ? 2 : 4); return; }
		nreads++;
		if (held(dt) == dt) { ggml_backend_tensor_get_async(be, t, dst, 0, ggml_nbytes(t)); reads.push_back({ t, dt, dst, row, heads_t, SIZE_MAX }); }
		else { keep.emplace_back(ggml_nbytes(t)); ggml_backend_tensor_get_async(be, t, keep.back().data(), 0, ggml_nbytes(t)); reads.push_back({ t, dt, dst, row, heads_t, keep.size() - 1 }); }
		pending = true;
	}
	void copy(ggml_tensor *src, ggml_tensor *dst)   /* a result into a tensor of its own on the device */
	{
		if (src->type == dst->type && ggml_are_same_shape(src, dst) && ggml_are_same_stride(src, dst) && async(src) && async(dst)) { ggml_backend_tensor_copy_async(be, be, src, dst); pending = true; return; }
		finish();
		copy_any_layout(src, dst);
	}
	void finish()
	{
		if (pending) ggml_backend_synchronize(be);
		pending = false;
		for (const Read &r : reads) {
			if (r.k != SIZE_MAX) from_held(r.dt, keep[r.k].data(), r.dst, ggml_nelements(r.t), r.row);
			if (r.heads_t) heads_transpose_host(r.dst, r.t->ne[0], ggml_nelements(r.t) / (r.t->ne[0] * r.t->ne[0]), r.dt == SK_FLOAT16 ? 2 : 4);
		}
		reads.clear();
		for (const Slice &sl : slices) { if (sl.conv) from_held(sl.dt, keep[sl.k].data() + sl.off, sl.dst, sl.nel, sl.row); else memcpy(sl.dst, keep[sl.k].data() + sl.off, sl.n); }
		slices.clear();
		groups.clear();
	}
};

bool contiguous(const DLTensor &t)
{
	int64_t acc = 1;
	for (int i = t.ndim - 1; i >= 0 && t.strides; i--) { if (t.shape[i] > 1 && t.strides[i] != acc) return false; acc *= t.shape[i]; }
	return true;
}

int64_t numel(const DLTensor &t) { int64_t n = 1; for (int i = 0; i < t.ndim; i++) n *= t.shape[i]; return n; }

/* the bytes of m packed in its shape's order (out), wherever they are: host memory, or a ggml device tensor of any device that m views with
 * any strides and offset (a strided view of a result of another device: round 59, it was refused as "a weight in memory it cannot read").
 * false: memory it cannot read */
bool host_bytes(const DLManagedTensorVersioned *m, std::vector<uint8_t> &out)
{
	const DLTensor &d = m->dl_tensor;
	const uint8_t *base = nullptr;
	std::vector<uint8_t> dev;
	if (d.dtype.bits % 8) return false;
	if (d.device.device_type == kDLCPU) base = (const uint8_t *)d.data;
	else if (d.device.device_type == kDLExtDev) {
		GT *g = nullptr;
		{ std::lock_guard<std::mutex> lk(gt_mu); if (gt_live.count(d.data)) g = (GT *)d.data; }
		if (!g || g->layout != LAYOUT_PLAIN) return false;
		if (g->away) gt_home(g);
		dev.resize(ggml_nbytes(g->t));
		ggml_backend_tensor_get(g->t, dev.data(), 0, dev.size());
		base = dev.data();
	} else return false;
	const size_t es = d.dtype.bits / 8 * d.dtype.lanes;
	const int64_t n = numel(d);
	out.resize((size_t)n * es);
	if (contiguous(d)) { memcpy(out.data(), base + d.byte_offset, out.size()); return true; }
	int64_t idx[SK_MAX_NDIM] = {0};
	for (int64_t k = 0; k < n; k++) {
		int64_t off = 0;
		for (int a = 0; a < d.ndim; a++) off += idx[a] * d.strides[a];
		memcpy(out.data() + (size_t)k * es, base + d.byte_offset + off * (int64_t)es, es);
		for (int a = d.ndim - 1; a >= 0; a--) { if (++idx[a] < d.shape[a]) break; idx[a] = 0; }
	}
	return true;
}

/* ---- plans ---- */

/* a value of the program in the graph: the tensor and the dtype it stands for */
struct Val { ggml_tensor *t = nullptr; int dt = -1; };

struct Plan;

/* how a result is written: a value of the graph (copied into the destination), or the memory of a bound input that the graph updated in place */
struct OutSpec { int32_t step; ggml_tensor *t = nullptr; bool zero = false; /* (a constant 0: any layout means it) */ int dt = -1; int alias_input = -1; int layout = 0; ggml_tensor *into = nullptr; int32_t into_flags = 0; bool no_into = false; bool ranged = false; int64_t rlo = 0, rhi = 0; int32_t range_k = -1; /* (round 96: Tr::out_range()) */ /* (round 84: a state computed in place as ggml's copy into this view; the node's flags before) */ };

/* an input leaf bound per run: the program input index, its leaf, how it arrives */
/* the graphs' own memory (activations), one per device for every plan: the plans run one at a time (g_mu), so they share it, as large as the largest
 * (a plan per composition of a batch, per prefill chunk: their memory added up did not fit next to a 27B model). A plan allocates again when another
 * ran since its last run */
struct SharedAlloc {
	ggml_gallocr_t ga = nullptr;
	const void *last = nullptr;   /* the plan whose tensors the memory holds */
	~SharedAlloc() { if (ga) ggml_gallocr_free(ga); }
};
std::map<int, std::weak_ptr<SharedAlloc>> shared_allocs;   /* device -> its memory (g_mu) */

/* the address of a large input before it is bound or uploaded (never read: every run binds or uploads it first) */
alignas(256) char lazy_mark[256];
/* (archs round 6) translate() runs where a client's program arrives (skein-node's supports and compile): a shape ggml refuses (its GGML_ASSERT in a reshape, a view) must not abort the
 * process. While translating, ggml's abort callback throws: translate() answers "unsupported" with ggml's message and the step */
thread_local bool tl_translating = false;
thread_local bool tl_running = false;   /* (issue #6) a run of a plan is on this thread's stack */
thread_local bool tl_cuda_oom = false;   /* ggml-cuda logged an out of memory error on this thread (its CUDA_CHECK aborts next) */
thread_local int32_t tl_translating_step = -1;
thread_local const sk_step *tl_translating_at = nullptr;
struct GgmlRefused : std::runtime_error { using std::runtime_error::runtime_error; };

struct InSpec { int32_t step; int index; ggml_tensor *leaf = nullptr; int dt = -1; bool alias_target = false; int layout = 0;
                int64_t bound = 0;
                bool raw = false;   /* raw: the leaf holds the input's bytes as the host has them (narrow integers, Bool: VIS_WIDEN widens them on the device) */
                ggml_tensor *wide = nullptr; struct VisOp *wop = nullptr; };   /* (raw) the leaf of the input held widened, a device tensor of ours bound there; the widening's node */   /* bound: integer arithmetic here takes its values within it (exact_ints()): checked when uploaded; 0: none */

/* host-made inputs (positions, masks) computed from a program input before each run */
int64_t attr_i(const sk_step &s, const char *n, int64_t d);
double attr_f(const sk_step &s, const char *n, double d);

struct Aux { int kind; int32_t pos_step; bool filled = false; ggml_tensor *t = nullptr; int64_t T = 0, MAX = 0, pad = 0, window = 0; int32_t slot_step = -1; int64_t B = 1, hk = 1, row = -1; bool bypos = false;
             int32_t starts_step = -1; int64_t N = 0, R = 0, NB = 0, S = 0, D = 0; bool fa_first = false; };   /* (compiler 4, item 1+4: AUX_VL_*, the flat token batch's: N tokens, R sequences, NB blocks of T, S slots) */
enum { AUX_ROWS, AUX_MASK, AUX_POS32, AUX_SLOT_ROWS, AUX_SLOT_MASK, AUX_SLOT_IDX, AUX_CAUSAL, AUX_SLOT_POS,
       AUX_VL_ROWS, AUX_VL_DIDX, AUX_VL_DSP, AUX_VL_DOUT, AUX_VL_PIDX, AUX_VL_PSP, AUX_VL_POUT, AUX_VL_ZERO, AUX_VL_PSLOT, AUX_VL_PMASK, AUX_VL_DSLOT, AUX_VL_DMASK, AUX_VL_FMASK, AUX_VL_FOUT };   /* (AUX_SLOT_POS: I32 [B][2], slot and position a row: the own decode attention) */   /* (AUX_CAUSAL: attention's causal mask, filled once) */   /* (AUX_POS32: positions p .. p + T - 1 as an I32 leaf, what ggml's ROPE and its fusions want;
                                                                        * AUX_SLOT_*: attention_kv with slots, per row b its slot and position) */
/* attention_kv with slots: a view of a pool at row b's slot, its offset set before each run (slot * stride) */
struct SlotView { ggml_tensor *view; int32_t slot_step; int64_t b; size_t stride; int32_t starts_step = -1; };   /* (starts_step: a flat token batch's, the slot of its first sequence of 2+ tokens) */
/* (round 91) attention_kv's keys, values and mask as flash attention reads them, cut to the positions in use: before each run ne[axis] is set to the
 * filled length rounded up to 256 (ggml-cuda's key stride: its fast paths want a multiple), at most MAX. pos_step: the position (one sequence) or the
 * rows' positions (slots: the largest) */
/* (round 93) the plugin's decode attention over slot pools (attn_decode.cu): its shape, the custom node's userdata (Plan::ad_ops) */
struct AdOp { int D, H, Hk, T, window; int64_t MAX, s_slot, s_pos, s_head; float scale; bool f16; };
struct LenView { ggml_tensor *t; int axis; int32_t pos_step; bool rows; int64_t T, MAX; int32_t starts_step = -1; int64_t prompts = 0; };   /* (starts_step: a flat token batch's first sequence of 2+ tokens, up to its end) */
/* (compiler 4, item 4) prompts > 0: a member of a flat token batch's attention that only a pass with at least that many sequences of two or more
 * tokens uses (the prompt chunks' flash attention, their blocks): MAX in such a pass, else 0, so that ggml skips it (an empty node). A pass of
 * decoding tokens ran both at their full size, their results dropped: 1.4 ms of the 8B's 7.4 a step of 16 streams, where the slot path took 5.9 */

/* ggml_argmax, the index never -1: ggml-cuda starts from -FLT_MAX with -1 and keeps only a larger value, so a row of -inf (or of -FLT_MAX) gave
 * index -1, and a take at it read the row before (min() of a row of +inf on ggml-cuda: another row's value); every value of such a row is
 * the largest, the first is index 0 */

/* ggml_get_rows of operands that start at the beginning of their buffer: Vulkan's get_rows asserts that neither its table nor its indices is a
 * view at an offset (round 75: the indices of a scan's step taken from a range, a slice of an arange) */
static ggml_tensor *get_rows(ggml_context *g, ggml_tensor *a, ggml_tensor *b)
{
	if (a->view_src && a->view_offs) a = ggml_cont(g, a);
	if (b->view_src && b->view_offs) b = ggml_cont(g, b);
	return ggml_get_rows(g, a, b);
}

static ggml_tensor *argmax0(ggml_context *g, ggml_tensor *t)
{
	return ggml_cast(g, ggml_relu(g, ggml_cast(g, ggml_argmax(g, t), GGML_TYPE_F32)), GGML_TYPE_I32);
}

/* a constant of dtype dt as the Float32 ggml computes with: rounded once to dt (a Float16 or BFloat16 constant from a double is not rounded
 * through the nearest Float32 first: 1 + 2^-8 + 2^-30 is BFloat16 1 + 2^-7, not 1) */
static float once(double c, int dt)
{
	if (dt != SK_FLOAT16 && dt != SK_BFLOAT16) return (float)c;
	uint16_t h;
	double r;
	sk_convert(SK_FLOAT64, &c, 1, (sk_dtype)dt, &h, 1, 1);
	sk_convert((sk_dtype)dt, &h, 1, SK_FLOAT64, &r, 1, 1);
	return (float)r;   /* (exact) */
}

/* where(equal(x, k) per row, fill, take(pool, slots)) with the pool written back at the same slots (set_rows): the rows whose x equals k are filled in
 * place before the run (a sequence starting in a slot), and the where is the take. x, the slots: inputs read on the host; k, fill: scalars */
struct SlotReset { ggml_tensor *pool; int32_t slot_step, x_step; int k_scalar, k_dt, fill_scalar, fill_dt; int64_t S; };

struct Weight { ggml_tensor *t; };

struct Plan;
void plan_gone(Plan *pl);   /* (the weight memory it reads forgets it) */
void graph_plan_gone(Plan *pl);   /* (ternary round 11: its run graphs leave the device's count) */

#ifdef SKEIN_GGML_CUDA_KERNELS
extern "C" void skein_graph_free(void *exec);   /* (run_graph.cu) */
extern "C" void skein_pool_alloc_test(ggml_backend_t be, size_t bytes);
extern "C" int skein_host_map(const void *p, size_t n);
extern "C" void skein_host_unmap(const void *p, size_t n);
#endif
/* (archs round 12) the read-ahead of mapped weights, on a thread of its own (read_ahead_async()): the thread holds only this, never the weights, so it
 * ends when `stop` is set (the WBuf that has the mapping is gone, or its pages were given back) or at the end of the ranges */
struct Prefetch {
	std::atomic<bool> stop{false}, done{false};
	std::atomic<int64_t> us{0};
};

struct Plan {
	int dev = -1;
	int quant_heads = 0;                    /* argmaxes of a product read through a 4-bit copy of its weight (Tr::quant_head()): backend_info's quant_heads */
	int joined = 0;                         /* products joined into others' (Tr::join_products()): backend_info's joined_products */
	int indexed = 0;                        /* (archs round 10) products of chosen experts read where the weights are (ggml_mul_mat_id): backend_info's indexed_products */
	std::vector<std::pair<const uint8_t *, size_t>> pf_maps; bool pf_started = false;   /* the ranges to read ahead, and whether the thread has started: it starts when the first run is done */
	std::shared_ptr<Prefetch> pf;           /* (archs round 12) the read-ahead's state: prefetch 1 is under way until pf->done */
	double prefetch_ms = 0;                 /* (archs round 10) the time the read_ahead() of those weights took at compile: backend_info's weights_prefetch_ms */
	int prefetch = 0;                       /* (archs round 10) weights read in place from a mapped file: 1 read ahead at compile, 2 not (more than the process may take): backend_info's weights_prefetch */
	int threads = 0;                        /* ggml-cpu: the threads of a run (option threads=N; default: half the hardware threads) */
	bool host_results = false;              /* option host_results: results without a destination in host memory (a pipeline stage's hand-overs) */
	std::map<int, int64_t> mmq_from;        /* option mmq_from=<type>:<rows>,...: ggml-cuda, a product of that weight type with that many activation rows
	                                         * or more (up to ggml's own MMVQ limit, 8) runs as MMQ (the activation padded to 9 rows); CausalLM::autoTune()
	                                         * measures where MMQ wins (a 3090, Q4_K: from 4 rows) */
	bool q4k_mma = true;                    /* option q4k_mma=off: no Q4_K product of the plugin's own (marlin.cu) */
	bool q4k_ordered = false;               /* (round 100) option q4k_mma_sums=ordered|atomic: the own Q4_K product's K-slice sums added in a fixed order
	                                         * (its deterministic path, as under deterministic plans) or with atomicAdd. Atomic sums gave runs of one
	                                         * process logits up to 0.5 apart (Qwen3-8B Q4_K_M, the Q8_1 activations of later layers amplifying their last bits);
	                                         * ordered cost 11 to 19% of decode at 8 and 16 sequences (a 3090, the Q4_K_M 8B to 27B), so atomic stays the default */
	bool awq_kernel = true;                 /* (round 91) option awq_kernel=off: a 4-bit AWQ product as ggml's Q4_1/Q5_0 (or dense) product, not the plugin's own */
	int64_t awq_mmq_from = 128;             /* (round 91) option awq_mmq_from=<rows> (0: never): under numerics 'mixed' an AWQ product of that many rows or more by
	                                         * ggml's MMQ (an exact Q5_0 copy written per product, the activation in Q8_1), fewer by the plugin's kernels in passes of 16.
	                                         * 128 from the 27B's prefill (3090): MMQ 355 against 512 tok/s in chunks of 64, 1055 against 540 in whole prompts of 1024;
	                                         * a fixed cost a product (the copy) of about 0.34 ms and 2.4 against 5.3 us a row */
	int awq_mv_rows = 1;                    /* option awq_mv_rows=<n> (0..4): an AWQ product of up to n activation rows by the mat-vec, more by the tensor cores
	                                         * (docs/design/quant-matvec.md: the round-91 kernel tables; the tensor cores win from 2 rows on the 27B's shapes) */
	int64_t f16_gemm_rows = 0;              /* option f16_gemm_rows=<n>: ggml-cuda, a Float16 weight times n rows or more as one cuBLAS product of the activation
	                                         * rounded to Float16, summed in Float32 (gemm_f16.cu), where the product's precision allows it ('high'); 0: never */
	std::vector<void *> rg_exec;            /* (round 88, SKEIN_GGML_RUN_GRAPHS=1) the run as one CUDA graph (run_graph.cu), made for the run whose key is rg_key; (round 96)
	                                         * more than one: a decode loop whose token goes from one device tensor to another and back alternates two keys; a deferred loop's
	                                         * results rotate through the pool's buffers, one key for each. Up to rg_cap: two, more when a graph that was let go is wanted again */
	std::vector<uint64_t> rg_key, rg_used;  /* (per graph kept: the run's key, and when it ran last) */
	std::vector<uint64_t> rg_evicted;       /* (the keys of the graphs let go lately: one of them wanted again says the capacity is smaller than the loop's period) */
	size_t rg_cap = 2;
	uint64_t rg_seen[8] = {};               /* (rg_seen: the keys of the last runs computed directly: a run of such a key again is captured; as many as the capacity can grow to) */
	bool rg_was_seen(uint64_t key) const { for (uint64_t k : rg_seen) if (k == key) return true; return false; }
	int rg_find(uint64_t key) const { for (size_t q = 0; q < rg_exec.size(); q++) if (rg_exec[q] && rg_key[q] == key) return (int)q; return -1; }
	int rg_ok = -1;                         /* whether the plan can be captured (-1: not decided yet; 0 after a capture that failed) */
	bool run_graph = true;                  /* (round 91) option run_graph=off: a plan with own nodes on ggml-cuda is not captured whole (without
	                                         * SKEIN_GGML_RUN_GRAPHS=1, which captures every plan); on: its run is one CUDA graph, ggml's own graphs off for its parts */
	bool ggml_graphs_off = false;           /* (round 91) ggml-cuda's own graphs are off for this plan's parts (its whole run is captured) */
	bool ggml_short = false;                /* (ternary round 11) ggml-cuda's own graphs off for this run: the device has not the memory to make one (graph_room()) */
	int64_t rg_captures = 0, rg_replays = 0;
	int64_t rg_misses = 0;                  /* (compiler 4) runs whose key was not the last run's: a binding or a layout that changes each run is never replayed */
	uint64_t rg_last = 0;
	int64_t layouts = 0;                    /* (compiler 4) runs that laid the graph out in the device's shared buffer again (the first, after another plan's run, after the working memory was given back) */
	int64_t graph_lets = 0;                 /* (ternary round 11) its run graphs let go for another plan's (graph_make_room()) */
	uint64_t gg_key = 0; int gg_same = 0; int64_t mem_reads = 0;   /* (compiler round 3) the key of the last run given to ggml's own graphs, and the runs in a row it had (0, 1, 2 = ggml has its graph: no memory read) */
	int64_t rg_fails = 0, graph_skips = 0;  /* (ternary round 11) instantiations of the run's graph that failed; runs made without a CUDA graph for want of memory */
	uint64_t rg_stamp = 0;                  /* (ternary round 11) when its run graph last ran (graph_make_room(): the least recently run are let go first) */
	uint64_t graph_budget = 0;              /* (ternary round 11) option graph_budget=<bytes>: the run graphs a device holds at most (0: GRAPH_BUDGET) */
	bool pool_test = false;                 /* (issue #6) option pool_test=1, a test hook, never a default: each run first asks ggml-cuda's pool of temporary memory for more than the device has free (what a server's decode step does when its pool must grow on a full card) */
	int64_t graph_test = 0;                 /* (ternary round 11) option graph_test=<n>, a test hook, never a default: n > 0, the device memory free for a CUDA graph is
	                                         * seen as at most n bytes; -n: the instantiations of the run's graph from the n-th on fail as out of memory (-1: every one) */
	int64_t io_ns = 0, all_ns = 0, nruns = 0;
	int64_t delay_us = 0;                   /* (round 103) option pass_delay_us="<device>=<us>;...": a test hook, a slower device (each run of a plan on that device
	                                         * computes this much longer; -1: every run fails, a device that breaks; -2: every compile runs out of memory); never a default */
	uint64_t w_uploaded = 0, w_shared = 0;   /* (round 104) its weights written to the device at compile, and those of other plans it uses (plan_info) */
	int64_t delay_row_us = 0;               /* (round 104) "<device>=<us>+<us a row>": and this much more a row of its inputs (a pass's cost that grows with its rows) */   /* (round 103) per run: its inputs' copies in and its results' out (the link), the whole run (g_plan_info) */
	bool op_prof = false;                   /* (archs round 11) SKEIN_GGML_OP_TIMES=1 at compile: each run computes node by node, waiting for each, and adds the time to op_times (plan_info's run_op_times) */
	std::unordered_map<const ggml_tensor *, std::string> step_of;   /* (op_prof) the name of the Skein operation whose step made the node */
	std::map<std::string, std::pair<int64_t, int64_t>> op_times;     /* (op_prof) "<skein op> > <ggml op> <type>": the nodes of a run and their time in ns, summed over the runs */
	int64_t part_ns = 0, part_n = 0;        /* (round 87, SKEIN_GGML_TRACE) the host's time in ggml's compute of the parts between own operations, and their number, a run */
	int64_t pass_rows = 0;                  /* (round 87) its products of Float16 weights go in parts of this many rows past it (g_plan_info) */
	bool attn_decode = true;                /* (round 93) option attn_decode=off: attention_kv over slot pools by the slots' gather and ggml's flash attention, not the
	                                         * plugin's own decode attention (attn_decode.cu: each row's slot read where it is, up to its filled length) */
	std::deque<AdOp> ad_ops;
	std::deque<VisOp> vis_ops;              /* the own conv2d, group_norm and upsampling nodes (vision.cu): each node's userdata */
	uint64_t *step_graph = nullptr;   /* (widen round 12, g_step_workspace(): ggml's allocator's figure for the whole graph's values) */
	uint64_t *step_own = nullptr;     /* (widen round 15, g_step_workspace(): the plan's own tensors, its small constants) */
	std::vector<uint64_t> *step_ws = nullptr, *step_scratch = nullptr;   /* (widen round 12, g_step_workspace(): a check translation) per step, what it makes
	                                                                     * beyond its results, and its own kernels' scratch */
	int conv_implicit = 0, conv_staged = 0;  /* (round 99) the own convolutions by kernel: the implicit one, the staged columns and a product (g_plan_info) */
	int matmul_views = 0;   /* (widen round 14) the products vision.cu's VIS_MATMUL computes (own_matmul()) */
	int attn_bf16 = 0, attn_scaled = 0;   /* (compiler 4) the plugin's attention kernels (forward and gradient) in BFloat16 (no scales), and in Float16 with the powers of two of v and dy */
	int epilogue_adds = 0;   /* (compiler 4) adds in a plugin kernel's epilogue (epilogue_add()) */
	int view_copies_own = 0;   /* (compiler 4) of the copies of views (view_copies), those the plugin's kernel makes (own_view_copies()) */
	int matmul_permuted = 0;   /* (compiler 4) batches of products written in their permute's layout (a head merge): no copy */
	int epilogue_scales = 0;   /* (compiler 4) scales by one value in a plugin kernel's epilogue (epilogue_scale()) */
	int epilogue_narrows = 0;   /* (compiler 4) casts to BFloat16 written by the plugin kernel itself (epilogue_narrow()) */
	int matmul_adds = 0;   /* (compiler 4) adds in a product's epilogue (fuse_matmul_adds()) */
	int widened_inputs = 0;   /* (compiler 4) inputs uploaded as their bytes and widened on the device (VIS_WIDEN) */
	int adamw_scaled = 0;   /* (compiler 4) AdamW updates of a scaled gradient by the plugin's kernel (VIS_ADAMW: the clip's coefficient read in the update) */
	int mt_adamw[2] = {}, mt_sumsq[2] = {}, mt_casts[2] = {};   /* (compiler 4) multi-tensor launches (VisOp::group): the AdamW updates and the sums of squares in them, and the launches */
	int attn_grad_bf16 = 0;   /* (compiler 4) the attention gradients that store dq, dk and dv as BFloat16 (io16 16) */
	int colsum_bf16 = 0;   /* (compiler 4) the column sums (VIS_COLSUM) that read a BFloat16 value as it is */
	/* sources of a node that only order it after another (fuse_bf16_casts(): a reader of a cast that another node writes reads that node too, and ggml then runs it
	 * after the writer): a bit for each source slot. They are no operands: whatever counts or indexes a node's operands goes through n_operands() */
	std::unordered_map<const ggml_tensor *, uint32_t> order_src;
	int n_operands(const ggml_tensor *t) const
	{
		auto it = order_src.find(t);
		return order_src_operands((const void *const *)t->src, GGML_MAX_SRC, it == order_src.end() ? 0 : it->second);
	}
	struct AttnFw { ggml_tensor *o, *lse; bool rows_first; };
	std::unordered_map<int32_t, AttnFw> attn_fw;   /* (compiler 4) an attention step's plugin result o ([B, H, T, D], rows_first: [B, T, H, D]) and its lse (VisOp::attn_lse) */
	int attn_fw_used = 0;   /* (compiler 4) attention gradients that read their forward's o and lse (VisOp::ag_fw) */
	/* (compiler 4) a softmax step's plugin kernel whose gradient (softmax_grad of its result) recomputes y as torch.compile's backward does:
	 * its operand's tensors (x, mask, scale), the rows' statistics it writes (st: max and 1 / sum a row) and its VisOp (the layout) */
	struct SmFw { ggml_tensor *x, *m, *sc, *st, *done; VisOp op; };   /* (done: a node after the forward, which the gradient reads: see SKOP_SOFTMAX) */
	std::unordered_map<int32_t, SmFw> sm_fw;
	int softmax_bf16_only = 0;   /* (compiler 4) of those, the softmaxes whose result is written in BFloat16 alone (its readers: casts to it and the gradient) */
	int softmax_recomputed = 0;   /* (compiler 4) softmax gradients that recompute y from the scores and the rows' statistics */
	int scores_bf16 = 0;   /* (compiler 4) of their scores, the products kept in BFloat16 (not written in Float32 for a widening): the bytes held for the backward */
	int softmax_fused = 0;   /* (compiler 4) softmaxes with a scale, a mask or a BFloat16 widening in their kernel's prologue (vis_softmax) */
	int gelu_colsums = 0;   /* (compiler 4) gelu_grad passes run in the prologue of the column sum of their result (fuse_gelu_colsum()) */
	int casts_fused = 0;   /* (compiler 4) the products' BFloat16 casts written by another node that passes over the value (fuse_bf16_casts()) */
	int matmul_bf16_weights = 0;   /* (widen round 14) of those, the products of a weight the plan's optimizer updates, read as its BFloat16 copy (autocast) */
	int conv_bf16 = 0;   /* (widen round 13) of those and the conv2d_grads, the ones whose Float32 operands are rounded to BFloat16 in the graph (autocast at 'medium') */
	int vis_conv_kind = 0;                  /* option conv2d_kernel=gemm | implicit: the staged columns and cuBLAS's product, or the implicit kernel, whatever the shape */
	bool vis_conv = true, vis_norm = true, vis_up = true, vis_attn = true, vis_linear = true;
	bool vis_ce = true;                      /* option cross_entropy_kernel=off: cross_entropy and its gradient through ggml's kernels and one-hot labels, not vision.cu's */
	bool vis_bn = true;                      /* (widen round 11) option batch_norm_kernel=off: batch_norm and its gradient through ggml's sums and broadcasts, not vision.cu's */
	bool vis_conv_grad = true;               /* (widen round 11) option conv2d_grad_kernel=off: conv2d_grad through ggml's operations (im2col, products, IM2COL_BACK), not vision.cu's */
	bool vis_attn_grad = true;               /* option attention_grad_kernel=off: attention_grad as its decomposition (scores, softmax, SOFT_MAX_BACK, four products), not vision.cu's fused backward */
	bool f16_sums = false;                  /* option f16_sums=on: the Float16 products of many rows summed in Float16 (vision.cu), not Float32 */  /* options conv2d_kernel=off, group_norm_kernel=off, upsample_kernel=off, attention_kernel=off: ggml's operations instead of the plugin's own (vision.cu) */
	bool conv_slots = true;                 /* option conv_slots=off: a slot pool's convolution states gathered, windowed and written back (no skein_conv_slots) */
	bool gdn_slots = true;                  /* option gdn_slots=off: a slot pool's gated delta states gathered and written back (no gdn_slots.cu) */
	bool tanh_own_used = false;             /* (ternary round 4) a Tanh of this plan is the plugin's kernel (plan_info "tanh": "own") */
	bool exact_tanh = true;                 /* (ternary round 4) option exact_tanh=off: ggml-cuda's tanh even where it is an approximation (tanh_exact()) */
	bool mv16 = true;                       /* (ternary round 7) option mv16=off: a Float16/BFloat16/Float32 weight of few rows times 2 to 16 rows by ggml-cuda's
	                                         * tile kernel, not the plugin's (mv_f16.cuh) */
	bool q8k_direct = true;                 /* (ternary round 3) option q8k_direct=off: ggml-cuda's MMQ of a Q4_K/Q5_K weight (more than 8 rows) reads the Q8_1
	                                         * activation's values dequantised (q8_round), not its source */
	int64_t q2s_from = 3, q2s_to = 16;      /* (ternary round 2) option q2s_rows=<from>:<to> | none: on ggml-cuda, the activation rows for which a Q2_0
	                                         * product under numerics 'llama.cpp' or 'mixed' is the plugin's own (ternary.cu: int8 tensor cores, a fixed
	                                         * order) instead of ggml's MMVQ/MMQ. The default from the 27B's shapes on a 3090 and an RTX PRO 6000
	                                         * (runs/ternary/round2.md) */
	int64_t mma_from = 3, mma_to = 32;      /* option q4k_mma_rows=<from>:<to>: under numerics 'mixed', the activation rows for which a Q4_K product is
	                                         * the plugin's own (else ggml's MMVQ/MMQ of the Q8_1 activation). CausalLM::autoTune() measures it per device;
	                                         * the default from the 3090's (docs/design/marlin-q4k.md, round 34): at 1 and 2 rows ggml's MMVQ is as fast
	                                         * and the step keeps ggml-cuda's fused gate+up+GLU and one graph; above 32 rows MMQ's int8 mma wins */
	bool own_ops = false;                   /* the graph has nodes the plugin runs itself (own_op) */
	std::unordered_set<const ggml_tensor *> gen_nodes;   /* the nodes of generated kernels (they write their results, no temporaries) */
	std::map<const ggml_tensor *, std::vector<ggml_tensor *>> gen_results;   /* (compiler round 7) per node of a generated kernel of several results: the nodes of its results after the first */
	int gen_result_nodes = 0;               /* (compiler round 6) the nodes that hold one result each of the generated kernels of several results */
	int gen_split = 0;                      /* of them, those that spread a row over several groups (elements independent: no reductions) */
	int gen_fused = 0;                      /* (compiler round 2) of them, those fusion formed from a graph's operations (the rest: a lowered loop's) */
	uint32_t lowering_conversions = 0;      /* (compiler 4) conversions the translation made itself for its steps' values (typed_note(); not a weight's, made once) */
	std::map<std::string, uint32_t> lowering_conv_by;   /* the same by the step's operation */
	int gen_kernels = 0;                    /* (compiler round 1) generated kernels in the graph (own nodes: libskein's "skein.kernel" steps, gen_kernels.cu) */
	std::deque<TpColl> tp_colls;            /* (tp round 3) the collectives of a tensor-parallel group (skein.tp_collective): each node's userdata */
	std::unordered_map<const ggml_tensor *, uint32_t> made;   /* the graph's tensors: the place of the step that made them in the order the program was written (sk_step.made) */
	bool host_mem = false;                  /* the device computes in host memory (ggml-cpu): it reads a host input where it is */
	bool quant_head = true;                 /* (round 98) Tr::quant_head(); option quant_head=off: the argmax of a product with a large dense weight reads the dense weight whole */
	float quant_head_sigmas = 6.0f;         /* option quant_head_sigmas=<x>: the candidates' bound, in standard deviations of the 4-bit copy's error */
	bool add_norm = true;                   /* (round 96) Tr::add_norm(); option add_norm=off: the add and the norm apart */
	bool map_lookups = false;               /* (round 96) tables only looked up in are read where they are in host memory, mapped for the device (ggml-cuda) */
	std::vector<ggml_context *> dctxs;      /* (ggml 1.0) the views that keep tensors allocated for a fused kernel (optimize_graph) */
	std::unordered_set<const ggml_tensor *> keep_views;   /* (those views: not readers of what they keep, recount_uses()) */
	ggml_context *mctx = nullptr;           /* those tables' tensors, their buffers (the host's memory) and the ranges mapped for them */
	std::vector<ggml_backend_buffer_t> mbufs;
	std::vector<std::pair<const void *, size_t>> hmaps;
	bool allocated = false;                 /* the graph's memory as the last run allocated it */
	std::vector<ggml_tensor *> last_bound;  /* the tensors that run bound to memory of their own */
	ggml_backend_t be = nullptr;
	const sk_program *p = nullptr;
	ggml_context *wctx = nullptr, *ictx = nullptr, *gctx = nullptr;
	ggml_context *lctx = nullptr;               /* the program's inputs: no memory of their own until a run uploads one */
	ggml_context *xctx = nullptr;               /* (round 84) the views states computed in place are copied into (OutSpec::into) */
	std::vector<ggml_backend_buffer_t> lbufs;   /* the memory of those that a run uploaded */
	/* (archs round 6) the small inputs a run uploads (a decode's positions, slots and tokens of its rows: 3 x 8 of 4 bytes) share one buffer: made on the host, one copy a run */
	ggml_backend_buffer_t spool = nullptr;
	size_t spool_cap = 0, spool_used = 0, spool_dirty = 0;
	int64_t last_reads = 0;   /* the copies of the last run's results from the device (plan_info: run_result_reads) */
	/* (the binding's analysis, memoised) what a run's binding of inputs and destinations makes of the graph (state pairs, results computed in their
	 * destinations, copies made nothing) depends on the bindings alone: bind_sig is everything it reads, bind_memory its outcome. A run whose
	 * signature is the last one's reuses it (a Trainer's step binds the same 461 weights and as many results every step). The signature: per input
	 * the device tensor (its address, its data, buffer, layout, size) and per result the destination (whether it is the device tensor's own wrapper, the
	 * device tensor's data, buffer, layout, size, device); nothing else is read: the plan's own flags (in_viewed, out_twice) are fixed with the
	 * plan, the state pairs only change here (a changed binding is a changed signature), and the allocation state is not read */
	struct BoundAt { ggml_tensor *t; void *data; ggml_backend_buffer_t buf; bool copy; };
	std::vector<uintptr_t> bind_sig;
	std::vector<BoundAt> bind_memory;
	bool bind_valid = false;
	int64_t bind_analyses = 0;
	std::vector<uint32_t> res_order;   /* (the order results are handed back in: fixed with the plan) */
	bool res_order_made = false;
	int64_t last_sets = 0;   /* the copies of the last run's inputs to the device (plan_info: run_input_copies) */
	std::vector<uint8_t> shost;
	std::map<const ggml_tensor *, size_t> spooled;   /* a pooled leaf: its offset in the buffer */
	ggml_backend_buffer_t wbuf = nullptr, ibuf = nullptr;
	bool begun = false;                         /* (decision 45) compile_begin()'s: laid out, nothing on the device yet (compile_finish()) */
	std::chrono::steady_clock::time_point tc[4];   /* (compile's timing: before and after the translation, before and after the memory plan) */
	size_t compute_bytes = 0;                   /* what this graph's values take in the device's graph memory (ggml_gallocr_reserve_n_size) */
	uint64_t temp_fixed = 0;                    /* (issue #7) the part of temp_bytes that does not grow with the tokens of a run */
	uint64_t temp_bytes = 0;                    /* (ternary round 12) on ggml-cuda: the products' temporaries at most (temp_bound()), held in the device's pools */
	bool temps_ran = false;                     /* (cleanup 3) a run of it was measured (temp_grew()): its temporaries are the device's measure */
	int temp_quiet = 0;                         /* (cleanup 3) its measured runs in a row that grew nothing (temp_mark(): three, and no more are read) */
	int64_t temp_test = 0;                      /* (ternary round 12) option temp_test=<n>, a test hook, never a default: the device memory free for temporaries is seen as at most n bytes */
	ggml_cgraph *gf = nullptr;
	std::shared_ptr<SharedAlloc> alloc;   /* the device's graph memory */
	std::vector<ggml_tensor *> placed;    /* the tensors it places there (no memory before the first run): cleared before it places them again */
	bool placed_known = false;
	std::vector<InSpec> ins;
	std::vector<std::pair<int, ggml_tensor *>> scalars;   /* scalar index, leaf (Float32 [1]) */
	std::map<int, int64_t> small_scalars;   /* scalar index -> the bound integer arithmetic here takes it within (exact_ints()): checked when a run passes it */
	std::vector<std::pair<int, uint32_t>> scalar_held;     /* per scalar: its step's dtype (-2: not looked up yet), the bits of the value its leaf holds
	                                                        * (uploaded when it changes: a slot pool's step has hundreds of constants, each upload a sync) */
	std::vector<OutSpec> outs;
	/* (round 83) a result that may be written into the memory of an input of the same size: a state a run updates in place (computeInto() with
	 * the state as its own destination). Its node comes after every read of that input (writes_after_reads()), so that a run whose destination
	 * is that input's memory computes the result there: no copy after the run. ok: the order holds (no reader of the input downstream of it) */
	struct StatePair { ggml_tensor *out; ggml_tensor *in; bool ok; bool copy = false; };
	/* (widen round 11) copy: out is a contiguous copy of the input (ggml_cont) whose memory a result is (itself, or a view of it: AdamW's update
	 * writes its copies of the weights and moments in place), and that result's destination is the input's memory. The copy is then nothing
	 * (op NONE for the run, computed in the input's memory) and the nodes that write into it come after every read of the input: an optimizer's
	 * new weights and moments are not held in the graph's memory as well (Qwen3-0.6B's step: 9 GB of them). writes_into(): those nodes */
	/* (round 84) what a run's binding looks at that the plan fixes, found once: per input, whether a result is it or a view of it; per result,
	 * whether another result is its node; per tensor, the graph's views of it (a run binding it elsewhere moves them along) */
	std::vector<char> in_viewed, out_twice;
	std::vector<char> in_fast;   /* (per input: bound by its device tensor alone for this binding: the loop of a run with the same signature binds it without a look) */
	std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> views_of;
	int views_nodes = -1;
	std::vector<StatePair> state_pairs;
	/* (compiler round 14) option in_place="<output>:<input>,...": the results the caller will give the memory of an input as their destination
	 * (a placement knows them from its first run's destinations, before the stage is compiled). The pairs are made when the plan is (declare_pairs()),
	 * and until the first run binds its results the graph's memory is measured and reserved with declared_bound marked as having memory of
	 * their own (BoundMark; second: a copy made nothing), as that run will have them: an AdamW step's new weights and moments were laid out as
	 * values of the graph until the first run (Qwen3-0.6B: 6 GB over what the step holds, reserved on the device and given back) */
	std::vector<std::pair<int, int>> declared;
	std::vector<std::pair<ggml_tensor *, bool>> declared_bound;
	std::vector<ggml_tensor *> declared_order;   /* the graph's nodes in their order before the declared pairs: a first run that binds other results has it again */
	std::vector<Aux> aux;
	std::vector<SlotView> slot_views;
	std::vector<LenView> len_views;
	bool attn_len = true;   /* (round 91) option attention_length=full: flash attention over the whole cache, not the positions in use */
	/* views made of a slot view (a reshape, a permute ...): ggml fixed their offset when they were made; per run the slot view's offset plus theirs within it */
	struct SlotDep { ggml_tensor *t; size_t sv; size_t delta; };
	std::vector<SlotDep> slot_deps;
	std::vector<std::pair<int32_t, int64_t>> set_rows_checks;   /* set_rows(pool, idx) with idx read on the host: the idx step, the pool's rows (0 .. rows - 1, before each run) */
	std::vector<std::pair<int32_t, int64_t>> slot_checks;   /* take(pool, slots) as one get_rows: the slots step, the pool's rows (checked before each run) */
	ggml_tensor *bad_index = nullptr;           /* per guarded index use (Tr::guard()), its indices minus their clamped values, or its count out of range (Tr::Bad): read back with the results */
	struct BadAt { size_t use; bool count; };
	std::vector<BadAt> bad_index_what;           /* (per element: the guarded use it is of, and whether it is that use's count) */
	std::vector<std::string> bad_index_msg;      /* (per guarded use: the operation's message) */
	/* the guard flags of the deferred runs, copied on the device when the run is queued (the plan's own tensor is written by the next run) with the run's event: read
	 * at a later run of the plan (the one after next: the next may be queued while it is read; at once when a run that waits comes), so that a guarded plan defers. A run's
	 * error is reported by the run that reads them, naming the run it came from */
	std::shared_ptr<GuardBox> box;
	std::vector<std::pair<int32_t, int64_t>> index_checks;   /* take()'s indices given as inputs: the step, the axis's length; the ones in host memory are
	                                                          * checked before each run (ggml's get_rows reads out of range, or aborts the process) */
	std::vector<SlotReset> slot_resets;
	/* (round 96) indices of one element computed from shapes, scalars and host inputs only (a decode step's last token, t - 1, with t a run-time size):
	 * computed on the host and checked before each run, not guarded in the graph (a guard's flag is read back after the run, which a run whose results
	 * stay on the device would wait for). step, valid range, the operation's name, the axis's length */
	struct ScalarCheck { int32_t step; int64_t lo, hi; std::string fn; int64_t dim; };
	std::vector<ScalarCheck> scalar_checks;
	std::vector<std::pair<int32_t, HostFill>> wdata;   /* weights made on the host: written and uploaded one at a time after allocation */
	std::vector<std::pair<int32_t, ggml_tensor *>> wparams;        /* params uploaded as they are */
	/* (0.1.0-beta2) the weights copied from a captured tensor on this device, and that tensor's writes then (GT::wver): copied again before a run
	 * when a run or a copy wrote it since (a training step's parameters, updated in place, then read by another plan: it read the first values) */
	struct DevParam { GT *g; ggml_tensor *w; uint64_t ver; };
	std::vector<DevParam> dev_params;
	/* (cleanup 11) the weights made on the host from device tensors' host copies, and those tensors' writes then (GT::wver): refilled before a run when one moved */
	struct Baked { std::string key; ggml_tensor *w; std::vector<std::pair<GT *, uint64_t>> srcs; };
	std::vector<Baked> baked;
	uint64_t refilled = 0;   /* (the weights this plan refilled: plan_info weights_refilled) */
	std::set<const ggml_tensor *> pinned_w;   /* (cleanup 10) the weights of it bound in place: the owner's memory, not counted as the plan's (plan_need()) */
	std::vector<GT *> pinned;   /* (cleanup 10) the captured device tensors of this plan's device that its weights are, bound where they are (pins held until it goes) */
	std::map<ggml_tensor *, std::string> wkey;   /* weights that other plans may have made already: what they are made of (a captured tensor, how) */
	std::map<ggml_tensor *, std::vector<int32_t>> wjoined;   /* weights that are captured tensors (their slots) as they are, one after another (Tr::join_products()) */
	std::vector<std::shared_ptr<struct WBuf>> held;   /* the weight memory of the plans whose weights this one uses, and its own */
	/* (ternary round 9) per buffer of another plan's that it shares (WBuf::id): the bytes of the tensors it reads there. A plan is charged those,
	 * not the whole buffer (a stage plan that found one 1 MiB mask in an unrelated plan's 1.9 GB of weights was charged the 1.9 GB) */
	std::map<uint64_t, uint64_t> reads;
	std::map<uint64_t, uint64_t> reads_drop;   /* (backlog sprint) of reads: the bytes of the tensors that are their captured tensors as they are (WBuf::src) */
	/* (compiler round 19) the tensors of weight memory this plan holds the source of (WBuf::readers): every tensor of the memory it made, and each
	 * one of another plan's it found by the captured tensor it has too */
	std::vector<std::pair<struct WBuf *, size_t>> vouch;
	std::mutex run_mu;
	/* (compiler round 4) a plan made for a bound (sk_program.ndim_classes: SK_BACKEND_BOUNDED_SHAPES): this is the plan at the bound (its memory
	 * the bound's), and the plan of each other token count is made from its program the first time that count runs (instance()): the program
	 * sized by sk_program_sized() and translated again, the weights and the device's graph memory shared, nothing compiled in libskein */
	struct Bounded {
		std::vector<std::string> opts;
		std::vector<const DLManagedTensorVersioned *> params; std::vector<const char *> paths; std::vector<uint64_t> offs;
		std::map<int64_t, std::unique_ptr<Plan>> at;
		std::map<int64_t, sk_sized_program *> sized;
		double made_ms = 0;   /* the time the plans of other counts took to make */
		~Bounded() { at.clear(); for (auto &kv : sized) sk_program_sized_free(kv.second); }
	};
	std::unique_ptr<Bounded> bounded;
	const Plan *from = nullptr;   /* (compiler round 4) a plan of a count made from a bound's plan: that plan (its node order and memory are the bound's) */
	int order_pick = -1;          /* the node order order_for_memory() took: -1 as built, else its index */
	~Plan()
	{
		plan_gone(this);
#ifdef SKEIN_GGML_CUDA_KERNELS
		graph_plan_gone(this);
		for (void *x : rg_exec) skein_graph_free(x);
		if (box) {   /* (flags nobody read: a warning, naming the plan and the run, there being no call left of this plan to raise it) */
			box_check(*box, true);
			for (auto &e : box->errors) if (host && host->log) { char w[900]; snprintf(w, sizeof w, "ggml: a plan (%d nodes, on %s) was freed with an error of a deferred run nobody was told of: %s", gf ? ggml_graph_n_nodes(gf) : 0, dev >= 0 && dev < (int)devs.size() ? devs[dev].name.c_str() : "?", e.second.msg.c_str()); host->log(SK_HINT_WARNING, w); }
		}
		for (auto &m : hmaps) skein_host_unmap(m.first, m.second);
#endif
		for (ggml_backend_buffer_t b : mbufs) ggml_backend_buffer_free(b);
		if (mctx) ggml_free(mctx);
		if (alloc && alloc->last == this) alloc->last = nullptr;   /* (a later plan at this address is not this one) */
		if (ibuf) ggml_backend_buffer_free(ibuf);
		if (gctx) ggml_free(gctx);
		for (ggml_context *c : dctxs) ggml_free(c);
		if (ictx) ggml_free(ictx);
		for (ggml_backend_buffer_t b : lbufs) ggml_backend_buffer_free(b);
		if (lctx) ggml_free(lctx);
		if (wctx) ggml_free(wctx);
		for (GT *g : pinned) gt_unpin(g);   /* (after the weights that name its memory are gone) */
		if (xctx) ggml_free(xctx);
	}
};

/* the weight memory of a plan, shared with the plans that use its weights (a model's step with and without logits, its prefill, ...: the
 * weights once on the device): freed with the last of them */
struct WBuf {
	std::shared_ptr<Prefetch> pf;         /* (archs round 12) its read-ahead thread's state: stopped with the WBuf */
	ggml_backend_buffer_t b = nullptr;
	uint64_t id = 0;                      /* never reused in the process (sk_plan_memory.weight_ids) */
	size_t bytes = 0;                     /* the device memory it takes */
	int dev = -1;
	/* residency (sk_backend.plan_reside; docs/design/project.md): the plan whose weight context holds its tensors made them; while the weights are
	 * not on the device, its tensors have no memory, and ggml_backend_alloc_ctx_tensors() of that context places them again */
	Plan *owner = nullptr;                /* (null once that plan is gone: its weight context is then kept here, while other plans use the memory) */
	ggml_context *ctx_kept = nullptr;     /* the gone maker's weight context, and its backend */
	ggml_backend_t be_kept = nullptr;
	std::vector<ggml_tensor *> tensors;   /* the owner's weights in it */
	std::vector<int32_t> param_of;        /* per tensor: the captured tensor it was uploaded from as it is (-1: made on the host) */
	std::set<Plan *> users;               /* every plan that reads it (the owner too) */
	std::atomic<int> where{0};            /* SK_RESIDE_DEVICE, SK_RESIDE_HOST, SK_RESIDE_DROP (read without g_mu: g_plan_memory_kinds) */
	std::vector<std::vector<uint8_t>> saved;   /* per tensor while away: its bytes (empty under SK_RESIDE_DROP: read from its captured tensor again) */
	uint64_t droppable = 0;               /* bytes of its tensors that are a captured host tensor as they are (a mapped file): read from it again */
	/* per tensor: the bytes of the captured tensors it is, one after another (one, or a joined weight's), or none (recorded at compile: the
	 * program's captured tensors are only given to compile(); they live as long as the compiled plan, which holds their expressions) */
	std::vector<std::vector<std::pair<const uint8_t *, size_t>>> src;
	/* (compiler round 19) per tensor: the live plans that read it. Each holds the captured tensor it was made from, at the address the weight
	 * cache's key and src name. With none left that tensor may be freed, and another put at its address: the tensor's cache entries go, src is
	 * forgotten, and it is neither saved nor written again when the memory moves (plan_gone()). The maker's captured tensors were read after it had
	 * gone while another plan still used the memory (a crash), and a new tensor at a freed one's address was given the old one's values */
	std::vector<uint32_t> readers;
	std::string spill;                    /* SK_RESIDE_SPILL: the file the saved bytes are in (in order; per tensor saved_len of them) */
	std::vector<uint64_t> saved_len;
	uint64_t host_bytes() const { uint64_t n = 0; for (auto &v : saved) n += v.size(); return n; }
	struct Ref { Plan *pl; ggml_tensor *t; size_t ti; size_t off; };
	std::vector<Ref> refs;                /* while away: the other tensors that point into it (views of a weight, another plan's use of it) */
	std::vector<std::pair<std::string, size_t>> wkeys;   /* the weight cache's entries that point at its tensors (key, tensor) */
	/* (archs round 9) weights a device in host memory reads where they are, in a mapped model file: no buffer of the device (b stays null), only
	 * the pages of the mapping. Counted as the plan's weights all the same (bytes, droppable: all of them), and moving them off (any SK_RESIDE_*
	 * but HOST) gives those pages back (page_out()); they are read from the file again on use, and they are never written. */
	bool in_place = false;
	std::vector<std::pair<const uint8_t *, size_t>> maps;   /* in_place: the weights' bytes */
	std::vector<ggml_backend_buffer_t> mbufs;             /* in_place: the CPU buffers over them (the tensors of every plan that reads them point here) */
	~WBuf() { if (pf) pf->stop = true; if (b) ggml_backend_buffer_free(b); for (ggml_backend_buffer_t m : mbufs) ggml_backend_buffer_free(m); if (ctx_kept) ggml_free(ctx_kept); if (!spill.empty()) unlink(spill.c_str()); }
};
/* whether the weight tensor i of a buffer is its captured tensor as it is, in host memory (SK_RESIDE_DROP reads it again; at compile only) */
bool rereadable(const struct Plan *o, int32_t pi);
void read_ahead(const uint8_t *at, size_t n);
void read_ahead_async(std::shared_ptr<struct Prefetch> pf, std::vector<std::pair<const uint8_t *, size_t>> maps);
/* (archs round 10) the activation type of ggml-cpu's product with a weight of type t (its type traits' vec_dot_type; GGML_TYPE_COUNT: none),
 * read from ggml-cpu itself (ggml_get_type_traits_cpu, found at run time), so a block type ggml adds needs no change here; without them
 * (ggml-cpu not loaded) Q8_0 for the five types known to */
ggml_type cpu_dot_type(ggml_type t)
{
	using traits_fn = const struct ggml_type_traits_cpu *(*)(enum ggml_type);
	static traits_fn fn = (traits_fn)dlsym(RTLD_DEFAULT, "ggml_get_type_traits_cpu");
	if (fn) { const ggml_type_traits_cpu *tr = fn(t); return tr && tr->vec_dot ? tr->vec_dot_type : GGML_TYPE_COUNT; }
	return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_1 || t == GGML_TYPE_Q5_1 ? GGML_TYPE_Q8_0 : GGML_TYPE_COUNT;
}

/* (archs round 10) whether ggml-cpu multiplies a weight of type t as it is by program p's Q8_1 activation (the dense product's q8_dot and the
 * indexed product of chosen experts alike): where it quantises the activation to Q8_0 or Q8_1, which give back the same q and d (the program's
 * product; gpt-oss's MXFP4 experts were missing from the list this replaces); where it quantises to Q8_K (the K-quants), under the numerics
 * 'mixed' and 'llama.cpp' (any contract: llama.cpp's own CPU product) unless the plan prefers accuracy or is deterministic. Else the weight is
 * dequantised to Float32 (a dense weight once, chosen experts every run): an 8B Q4_K_M held as 32 GB of Float32 on the CPU, its decode at
 * Float32's bandwidth */
bool cpu_dot_q8(ggml_type t, const sk_program *p)
{
	ggml_type d = cpu_dot_type(t);
	if (d == GGML_TYPE_Q8_0 || d == GGML_TYPE_Q8_1) return true;
	return d == GGML_TYPE_Q8_K && (p->numerics == SK_NUMERICS_MIXED || p->numerics == SK_NUMERICS_LLAMACPP) && p->prefer != SK_PREFER_ACCURACY && p->deterministic <= 0;
}
/* (cleanup) whether the lowering runs matmul step m of p on device d (an index of devs) as ggml_mul_mat_id over its 3-D weight as it is: the products
 * of a mixture's chosen experts, read where they are, their gather (the take and its cast) never made. matmul(x, permute(cast?(take(W, ids, 0)),
 * [0, 2, 1] or [0, 1, 3, 2])), W [experts, out, in], ids of one dimension less than the batch's, x [.., rows, 1, in] with one row per id or one row;
 * on a device whose products with blocks multiply in floating point (Dev::float_qmm), else with the activation a dequantised Q8_1 quantisation that
 * the numerics keep (libskein removes those where the numerics resolve to 'exact', and asks units() with them resolved for the device) and, on
 * ggml-cpu, a weight it multiplies as it is by that activation (cpu_dot_q8()). A dimension not known yet (-1) passes (the compiled program has
 * them all). The one answer: Tr::step lowers the product by it, Tr::unmade_gather() lets its gather past the 2^31 refusal, g_units() groups by it */
bool mul_mat_id_of(const sk_program *p, uint32_t m, int d)
{
	auto op = [&](int32_t k, int o) { return k >= 0 && (uint32_t)k < p->nsteps && p->steps[k].kind == SK_STEP_OP && p->steps[k].op == o; };
	if (d < 0 || (size_t)d >= devs.size() || !op((int32_t)m, SKOP_MATMUL) || p->steps[m].noperands < 2) return false;
	const sk_step &ms = p->steps[m], &a = p->steps[ms.operands[0]], &bs = p->steps[ms.operands[1]];
	const int nd = bs.ndim;
	if (!op(ms.operands[1], SKOP_PERMUTE_DIMS) || !bs.noperands
		|| !((nd == 3 && bs.iv[0] == 0 && bs.iv[1] == 2 && bs.iv[2] == 1) || (nd == 4 && bs.iv[0] == 0 && bs.iv[1] == 1 && bs.iv[2] == 3 && bs.iv[3] == 2))) return false;
	const int32_t ct = bs.operands[0], tk = op(ct, SKOP_CAST) ? p->steps[ct].operands[0] : ct;
	if (!op(tk, SKOP_TAKE) || p->steps[tk].noperands < 2 || p->steps[tk].iv[0] != 0) return false;
	const sk_step &t = p->steps[tk], &W = p->steps[t.operands[0]], &ids = p->steps[t.operands[1]];
	if (W.ndim != 3 || ids.ndim != nd - 2 || held(ids.dtype) != SK_INT32 || a.ndim != nd || a.dims[nd - 2] != 1) return false;
	int64_t k = 1, rows = 1;
	bool known = true;
	for (int x = 0; x < nd - 2; x++) { k *= ids.dims[x]; rows *= a.dims[x]; known = known && ids.dims[x] > 0 && a.dims[x] > 0; }
	if (known && (k <= 0 || (rows != 1 && rows != k))) return false;
	if (W.dims[2] > 0 && a.dims[nd - 1] > 0 && W.dims[2] != a.dims[nd - 1]) return false;
	if (devs[d].float_qmm) return true;
	const bool aq = p->numerics != SK_NUMERICS_EXACT && op(ms.operands[0], SKOP_CAST) && op(a.operands[0], SKOP_CAST) && p->steps[a.operands[0]].dtype == SK_Q8_1;
	return aq && (!devs[d].cpu || cpu_dot_q8(gtype(W.dtype), p));
}
std::atomic<uint64_t> wbuf_serial{1};
std::mutex wcache_mu;
struct WEntry { std::weak_ptr<WBuf> owner; ggml_backend_buffer_t buffer; void *data; size_t ti = SIZE_MAX; };   /* ti: the tensor of owner it is (none: one read in place) */   /* buffer: the weight's own (ggml splits a large allocation into several) */
std::map<std::string, WEntry> wcache;   /* key (device, source, transform) -> where the weight is */
bool wbuf_restore(WBuf *h);

/* ---- the translation ---- */

const uint8_t *param_bytes(const sk_program *p, int32_t slot);
bool hadamard_param(const sk_program *p, int32_t slot);
std::shared_ptr<std::vector<uint8_t>> param_host_keep(const sk_program *p, int32_t slot);
struct GT;
GT *param_gt(const sk_program *p, int32_t slot);
bool measure_values(ggml_gallocr_t ga, ggml_cgraph *gf, const int *nodes, const int *leafs, size_t *sizes);

#ifdef SKEIN_GGML_CUDA_KERNELS   /* the plugin's own kernels on ggml-cuda's stream (marlin.cu) */
extern "C" {
bool skein_q4k_mma_in_range(const void *w, int64_t K, int64_t R0, int64_t R1);
bool skein_q4k_mma_available(ggml_backend_t be);
int skein_q4k_mma_mul(ggml_backend_t be, const void *w, const float *x, float *y, int64_t K, int64_t N, int64_t B, bool det);
int skein_gemm_f16(ggml_backend_t be, const void *w, const float *x, float *y, int64_t K, int64_t N, int64_t M);
int skein_mv16(ggml_backend_t be, const void *w, int wtype, const float *x, float *y, int64_t K, int64_t N, int64_t M);
bool skein_mv16_takes(ggml_backend_t be, int64_t K, int64_t N, int64_t M);
size_t skein_awq_bytes(int64_t K, int64_t N);
size_t skein_q2s_bytes(int64_t K, int64_t N);   /* (ternary.cu) */
int64_t skein_q2s_groups(int64_t N);
void skein_q2s_repack(const uint8_t *blocks, uint8_t *dst, int64_t K, int64_t N, int64_t g0, int64_t g1);
int skein_q2s_mul(ggml_backend_t be, const void *w, const float *x, float *y, int64_t K, int64_t N, int64_t B);
int64_t skein_awq_rows(int64_t K, int64_t N);
void skein_awq_repack(const uint8_t *qb, const uint16_t *sb, const uint8_t *zb, uint8_t *dst, int64_t K, int64_t N, int64_t r0, int64_t r1);
void skein_awq_repack_part(const uint8_t *qb, const uint16_t *sb, const uint8_t *zb, uint8_t *dst, int64_t K, int64_t N, int64_t off, int64_t r0, int64_t r1);
int skein_awq_mul(ggml_backend_t be, const void *w, const float *x, float *y, int64_t K, int64_t N, int64_t B, bool det, int mv_rows, int64_t mmq_from,
                  bool staged, float *const *more_y, const int64_t *more_n, int more);
bool skein_mmid_capturable(const ggml_tensor *node, int device);
int skein_backend_device(ggml_backend_t be);
void skein_ggml_graph_off(ggml_backend_t be, const void *key, bool off);
int skein_capture_begin(ggml_backend_t be);
bool skein_event_done(ggml_backend_event_t e);
int skein_capture_end(ggml_backend_t be, bool ok, void **exec);
extern bool skein_graph_fail_next;
extern size_t *skein_graph_bytes_seen;
int skein_graph_launch(ggml_backend_t be, void *exec);
void skein_graph_free(void *exec);
int skein_argmax(ggml_backend_t be, const float *x, float *out, int64_t n, int64_t rows);
size_t skein_qhead_bytes(int64_t K, int64_t N);
double skein_qhead_quant(const uint16_t *w, int bf16, uint8_t *dst, int64_t K, int64_t N, int64_t r0, int64_t r1);
int skein_qhead_argmax(ggml_backend_t be, const void *wq, const void *wf, int bf16, const float *x, float *out, int64_t K, int64_t N, int64_t rows, float sigmas);
int skein_add_rms_norm(ggml_backend_t be, const float *a, const float *b, const float *w, float *sum, float *dst, int64_t ncols, int64_t rows, float eps);
int skein_gather_rows(ggml_backend_t be, const float *x, const int32_t *idx, float *dst, int64_t len, int64_t k, int64_t rows);
int skein_q8_round(ggml_backend_t be, const float *x, float *dst, int64_t n);
int skein_tanh(ggml_backend_t be, const float *x, float *y, int64_t n);
int skein_select(ggml_backend_t be, const float *c, const float *a, const float *b, float *dst, int64_t n, int c1, int a1, int b1);
int skein_select_gt(ggml_backend_t be, const float *x, const float *y, const float *a, const float *b, float *dst, int64_t n, int x1, int y1, int a1, int b1);
int skein_scatter_add_rows(ggml_backend_t be, const float *m, const float *u, const int32_t *idx, float *dst, int64_t R, int64_t M, int64_t N);
int skein_attn_decode(ggml_backend_t be, const float *q, const void *k, const void *v, const int32_t *sp, float *out, int B, int T, int H, int Hk, int D,
                      int64_t MAX, int64_t s_slot, int64_t s_pos, int64_t s_head, bool f16, float scale, int window);
int skein_tp_collective(ggml_backend_t be, const TpColl *c, const TpShape *sh, const float *x, float *out);
int skein_conv_slots(ggml_backend_t be, const void *x, void *pool, const int32_t *slots, const float *w, float *dst, int f16, int silu, int64_t C, int64_t K, int64_t B, int64_t xs, const int32_t *starts);
int skein_gdn_slots(ggml_backend_t be, const float *q, const float *k, const float *v, const float *g, const float *beta, void *pool, bool f16, const int32_t *slots, float *dst, int64_t S_v, int64_t H, int64_t T, int64_t B, int64_t Hk, bool tiled, int64_t vt, int64_t vb, const int32_t *starts);
}
#endif
/* a node of the graph that the plugin runs itself (a ggml_custom_4d placeholder: ggml-cuda has no custom operations): run() computes the graph up to
 * it, launches it on the backend's stream, and goes on */
void own_op_cpu(ggml_tensor *, int, int, void *) { fprintf(stderr, "ggml plugin: an own operation reached ggml\n"); abort(); }
extern bool g_run_graphs;
/* a custom node's parameters, copied out (widen round 4: they were read through a cast of op_params, an int32_t array, to the struct of pointers:
 * a misaligned read, UBSan's report under ASan; ggml-cpu copies them too) */
#ifdef SKEIN_GGML_CUDA_KERNELS
constexpr bool own_kernels = true;   /* (the plugin was built with its CUDA kernels: marlin.cu, gdn_slots.cu, ...) */
#else
constexpr bool own_kernels = false;  /* (not: a plan must not hold a node its run cannot compute) */
#endif
static inline ggml_custom_op_params custom_params(const ggml_tensor *t) { ggml_custom_op_params p; memcpy(&p, t->op_params, sizeof p); return p; }
bool own_op(const ggml_tensor *t) { return t->op == GGML_OP_CUSTOM && custom_params(t).fun == own_op_cpu; }
/* the own operation of random numbers (its userdata): float(philox(seed, offset) >> shift), srcs seed, offset, shift (scalars) */
char philox_own;
/* the own operation of scatter_add on a device without GET_ROWS_BACK (its userdata): srcs m [R, M] (rows of R values), u [R, N], indices [N] (I32,
 * not negative): m + the rows of u summed into rows indices[i], each sum from zero in the indices' order (ggml-cpu's and ggml-cuda's GET_ROWS_BACK) */
char scatter_add_own;
/* the own operations of scatter_max and scatter_min (ggml has neither): srcs m [R, M], u [R, N], indices [N] as scatter_add_own's; the rows indices[i]
 * take the largest (smallest) of their updates, NaN winning; the other rows m's (x's own value does not take part) */
char scatter_max_own, scatter_min_own;
/* the own operation of the gated delta rule of several rows whose states sit in a slot pool (gdn_slots.cu, ggml-cuda): srcs q, k ([dk, Hk, T, B]: key head h / (Hv / Hk) for value head h), v, g, beta, the
 * pool ([dk, dv, H, S], ggml's order), the rows' slots (I32 [B]); the result the rule's output [dv, H, T, B], the states advanced in the pool */
char gdn_slots_own, gdn_slots_own_tiled;   /* (the key heads grouped over the value heads, or tiled: ternary round 3) */
/* (round 92) the own operation of one token's causal convolution of several rows whose states sit in a slot pool (gdn_slots.cu, skein_conv_slots):
 * srcs x [C, 1, B] and the pool ([K - 1, C, S], ggml's order) in one dtype (Float16 or Float32), the rows' slots (I32 [B]), w [K, C] (Float32); the
 * result y [C, 1, B] (Float32, ggml's ssm_conv sum, through silu or not), each row's window moved on by its token in the pool */
char conv_slots_own[2];   /* (userdata &conv_slots_own[silu]: y through ggml's silu) */
/* the own operation of argmax (gdn_slots.cu, skein_argmax): src x [n, rows] (Float32, contiguous); the result [rows, 3] (Tr::argmax) */
char argmax_own_op;
/* (round 98) the own operation of the argmax of a product with a large dense weight (qhead.cu, skein_qhead_argmax; Tr::quant_head): src x [K, rows]
 * (Float32), the weight's 4-bit copy, the dense weight (Float16: &quant_head_own[0], BFloat16: [1]); the result [rows, 3] as argmax_own_op's */
char quant_head_own[2];
static_assert(sizeof(ggml_custom_op_params) <= 56 && GGML_MAX_OP_PARAMS >= 60, "add_norm_own's eps after ggml's custom parameters");
char scatter_rows_own;   /* (widen round 5) srcs m [R, M], u [R, N], indices [N] (I32) as scatter_add_own's, on ggml-cuda: atomicAdd (gdn_slots.cu, skein_scatter_add_rows) */
char scatter_rows_zero_own;   /* (compiler 4) the same into zeros (a gradient of take(): scatter_add into zeros): src 0 one value, not read; the result is set to 0 first */
char select_own;   /* (round 96) srcs c, a, b (Float32, each n values or one): [n], c != 0 ? a : b (where() on ggml-cuda, from 65536 values) */
char select_gt_own;   /* (widen round 14) srcs x, y, a, b (Float32, each n values or one): [n], x - y > 0 ? a : b (select of step(x - y): ReLU, its gradient) */
char tanh_own;       /* (ternary round 4) srcs x (Float32, contiguous): tanh to Float32's accuracy (exact_math.cu), where ggml's is an approximation */
char q8_round_own;   /* (ternary round 2) srcs x (Float32, contiguous): x through ggml-cuda's Q8_0 quantisation and back (the Q8_1 cast's values, read dequantised) */
char gather_own;   /* (round 96) srcs x [len, rows] (Float32), idx [k, rows] (Int32): [1, k, rows], x's values at idx per row (topk()'s values on ggml-cuda) */
char add_norm_own;   /* (round 96) srcs a, b [H, rows] (Float32), the weight [H] or none: [H, rows, 2], the sum a + b and rms_norm(sum) * weight (gdn_slots.cu,
                      * skein_add_rms_norm); eps at op_params + 56 */
char gemm_f16_own;   /* (round 87) a Float16 weight times many rows as one tensor-core product, summed in Float32 (gemm_f16.cu) */
char mv16_own;       /* (ternary round 7) a Float16/BFloat16/Float32 weight of few rows times 2 to 16 rows (mv_f16.cuh, gemm_f16.cu) */
/* (round 91) the own operation of a 4-bit AWQ product (awq.cu, qmv_awq.cuh): srcs x [K, rows] (Float32), the weight's device copy (I8, its layout);
 * userdata &awq_own[det][mv_rows][q8]: the tensor-core kernel's K slices added in order, the rows up to which the mat-vec runs, whether the
 * activation may be rounded to Q8_1 (numerics 'mixed': from the plan's awq_mmq_from rows ggml's MMQ of an exact Q5_0 copy, awq.cu) */
char awq_own[2][5][2];
/* (ternary round 2) the own operation of a Q2_0 product (ternary.cu): srcs x [K, rows] (Float32), the weight's device copy (I8, its layout) */
char q2s_own;

/* (compiler round 1) a generated kernel (libskein's "skein.kernel" step: skein_plugin.h): its source compiled for a CUDA device with the dtypes the
 * plugin holds its operands and results in; an own node whose userdata is the GenKernel, srcs the operands (contiguous), its value the results one
 * after another (one ggml type). Made once per source, dtypes and device, kept for the process (g_gen) */
struct GenKernel {
	std::string ptx, entry;   /* (ptx: the PTX text of a CUDA kernel, the SPIR-V module of a Vulkan one) */
	bool vulkan = false;
	int nptrs = 0;
	int threads = 0, splits = 1;   /* (splits: the groups a row is spread over) */
	int rows_a_group = 1;   /* (compiler 4) rows a group (a warp a row): the launch gives the rows (sk_rows) */
	int64_t sub_rows = 1;   /* (compiler 4) each row run as sub_rows rows */
	int64_t shared = 0;
	std::vector<int64_t> row_elems;   /* (compiler round 2) per result its elements a row: the rows are the run's (a node's elements / their sum) */
	int64_t row_total = 0;
	double compile_ms = 0;
	bool cached = false;
	void *fn = nullptr;   /* (loaded on its device when a plan is made: gen_kernels.cu) */
	int cuda_dev = -1;
	uint32_t max_groups = 0;   /* (vulkan: the most groups a launch may have) */
	std::vector<int64_t> row_stride;   /* (compiler round 5, CUDA) per operand: its elements a row where the launch gives its row stride (gen_row_stride), else 0 */
};
std::mutex g_gen_mu;
std::map<std::string, std::unique_ptr<GenKernel>> g_gen;
std::set<const void *> g_gen_set;
bool gen_kernel_op(const void *ud) { std::lock_guard<std::mutex> lk(g_gen_mu); return g_gen_set.count(ud) > 0; }
/* (compiler round 6) a generated kernel of several results: each result is a node of its own type and size, freed after its own last
 * reader. (round 7) The kernel's node holds the first result; each further result is an own node of this userdata, which computes nothing:
 * its sources are the kernel's operands and the kernel's node, and it comes directly after the kernel's node in the graph
 * (gen_results_adjacent()), so ggml's allocator gives it its memory while everything the kernel reads is still alive, and before any other
 * node is laid out; the kernel's node writes them all (Plan::gen_results names them). A reader of a result reads a node made after the
 * launch whatever view it takes of it. Round 6 had a holder per result BEFORE the kernel's node and the results as views of the holders
 * that named the kernel's node as a second source: a reader that takes a view's memory by its root (the plugin's reshapes do) read the
 * holder, the kernel's node was in no path to the outputs, and the result was never written (a grouped convolution's columns: wrong
 * values, tools/diffops; tests/ggml/fusion_results_read_by_root.phpt). Until round 6 the results were views of ONE node, alive until the
 * last reader of any: a residual sum and its norm in one kernel kept the normed value for a whole layer */
const int gen_holder_own = 0;
/* (compiler round 2) the rows generated kernel s runs at a run's sizes: res_n per result, op_n per operand their elements (-1: not known). 0:
 * not known yet; -1: the sizes are not those the kernel was made for (why) */
int64_t gen_rows(const sk_step &s, const std::vector<int64_t> &res_n, const std::vector<int64_t> &op_n, std::string &why);
/* (vulkan round 1) the same on ggml-vulkan (gen_vulkan.cpp) */
#ifdef SKEIN_GGML_VULKAN_KERNELS
struct SkGenVkInfo { uint32_t shared_max, max_invocations, max_groups_x, max_group_x, max_push; int denorm32, infnan32, bda, coopmat; };
extern "C" int skein_genvk_device(ggml_backend_t be, SkGenVkInfo *info, char *err, size_t n);
extern "C" int skein_genvk_load(ggml_backend_t be, const void *spv, size_t size, int nptrs, void **fn, char *err, size_t n);
extern "C" int skein_genvk_launch(ggml_backend_t be, void *fn, unsigned grid, ggml_tensor *const *ts, const size_t *offs, int nts, char *err, size_t n);
extern "C" int skein_genvk_flush(ggml_backend_t be, char *err, size_t n);
constexpr bool vk_kernels = true;
#else
constexpr bool vk_kernels = false;
#endif
/* (vulkan round 1) generated kernels on ggml-vulkan are opt in: SKEIN_VULKAN_KERNELS=1 (each kernel ends ggml's part of the graph, which costs more than the fusion saves) */
bool vulkan_kernels_wanted() { const char *e = getenv("SKEIN_VULKAN_KERNELS"); return e && *e && atoi(e) > 0; }
#ifdef SKEIN_GGML_CUDA_KERNELS
extern "C" int skein_gen_load(int device, const char *ptx, const char *entry, void **fn, char *err, size_t n);
extern "C" int skein_gen_device(int device, int *shared_max, char *arch, size_t n);
extern "C" int skein_gen_launch(ggml_backend_t be, void *fn, unsigned grid, unsigned threads, void *const *ptrs, int nptrs, const int *ints, int nints);
#endif

/* Philox4x32-10 (core's decomposition of philox, ops.cpp): the 4 words of counter block j from the offset are elements 4j .. 4j+3 */
void philox_words(uint64_t seed, uint64_t offset, uint32_t *out, int64_t n)
{
	for (int64_t j = 0; 4 * j < n; j++) {
		uint64_t ctr = (uint64_t)j + offset;
		uint32_t c0 = (uint32_t)ctr, c1 = (uint32_t)(ctr >> 32), c2 = 0, c3 = 0, k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
		for (int r = 0; r < 10; r++) {
			if (r) { k0 += 0x9E3779B9u; k1 += 0xBB67AE85u; }
			uint64_t p0 = (uint64_t)c0 * 0xD2511F53u, p1 = (uint64_t)c2 * 0xCD9E8D57u;
			uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0, n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
			c1 = (uint32_t)p1; c3 = (uint32_t)p0; c0 = n0; c2 = n2;
		}
		uint32_t w[4] = { c0, c1, c2, c3 };
		for (int k = 0; k < 4 && 4 * j + k < n; k++) out[4 * j + k] = w[k];
	}
}

/* philox's step i as ggml runs it: every reader a right shift of its bits by a scalar, every reader of those a cast to a float (random_uniform's
 * form). ggml has no 32-bit unsigned integers: the plugin computes those floats itself (an own operation), on the host, where the graph reaches them */
bool philox_as_floats(const sk_program *p, uint32_t i)
{
	auto readers = [&](uint32_t k, auto ok) {
		bool any = false;
		for (uint32_t r = k + 1; r < p->nsteps; r++) for (uint32_t j = 0; j < p->steps[r].noperands; j++) if ((uint32_t)p->steps[r].operands[j] == k) { if (!ok(r, j)) return false; any = true; }
		for (uint32_t o = 0; o < p->noutputs; o++) if ((uint32_t)p->outputs[o] == k) return false;
		return any;
	};
	auto scalar = [&](int32_t k) { while (p->steps[k].kind == SK_STEP_OP && p->steps[k].op == SKOP_CAST) k = p->steps[k].operands[0]; return p->steps[k].kind == SK_STEP_OP && p->steps[k].op == SKOP_CONSTANT && p->steps[k].ndim == 0; };
	return readers(i, [&](uint32_t r, uint32_t j) {
		const sk_step &sh = p->steps[r];
		return sh.kind == SK_STEP_OP && sh.op == SKOP_BITWISE_RIGHT_SHIFT && j == 0 && scalar(sh.operands[1])
			&& readers(r, [&](uint32_t c, uint32_t) { const sk_step &x = p->steps[c]; return x.kind == SK_STEP_OP && x.op == SKOP_CAST && (x.dtype == SK_FLOAT32 || x.dtype == SK_FLOAT16 || x.dtype == SK_BFLOAT16); });
	});
}
bool host_readable(const sk_program *p, int32_t k);

static thread_local std::vector<uint8_t> *tl_own_steps;
static void own_step(int32_t k);   /* (below: the steps a translation computes inside an operation of its own) */
/* (compiler 4) sk_backend.compute_dtypes: while set, a translation notes per step the dtype a step of the kinds below is computed in where it
 * converts its operands or its result (f32(), as_dt()): the one account of it, the translation's own (g_compute_dtypes). Outside it the count
 * of such conversions a plan's translation still made (Plan::lowering_conversions: 0 where libskein made them steps) */
static thread_local std::vector<int32_t> *tl_compute_dts = nullptr;
extern thread_local int32_t tl_translating_step;
extern thread_local const sk_step *tl_translating_at;
static bool typed_kind(const sk_step *s)
{
	if (!s || s->kind != SK_STEP_OP) return false;
	switch (s->op) {
	case SKOP_CAST: return false;
	SKOP_CASES_UNARY_FLOAT case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_DIV: case SKOP_SILU: case SKOP_GELU: case SKOP_CONCAT: return s->dtype == SK_BFLOAT16 || s->dtype == SK_FLOAT16;
	default: return false;
	}
}
/* (compiler 4) a Float32 product the translation computes from BFloat16 copies of its operands (own_matmul()'s to16): in see-mode, its
 * operands declared BFloat16 (libskein writes the casts and the product's Float32 result, matmul's iv[1]) */
[[maybe_unused]] static void product_note()   /* (own_matmul(): the CUDA kernels' build only) */
{
	const sk_step *s = tl_translating_at;
	if (!tl_compute_dts || !s || s->kind != SK_STEP_OP || s->op != SKOP_MATMUL || s->dtype != SK_FLOAT32 || s->niv >= 2) return;
	if (tl_translating_step >= 0 && (size_t)tl_translating_step < tl_compute_dts->size()) (*tl_compute_dts)[(size_t)tl_translating_step] = SK_BFLOAT16;
}
/* a conversion the translation of the current step makes (to or from Float32): noted (see above) */
static void typed_note(bool check, Plan *pl)
{
	if (tl_compute_dts) {   /* (see-mode: a declaration, for the kinds libskein types) */
		if (typed_kind(tl_translating_at) && tl_translating_step >= 0 && (size_t)tl_translating_step < tl_compute_dts->size()) (*tl_compute_dts)[(size_t)tl_translating_step] = SK_FLOAT32;
		return;
	}
	if (check || !pl || (tl_translating_at && tl_translating_at->kind == SK_STEP_OP && tl_translating_at->op == SKOP_CAST)) return;   /* (a plan's translation:
	                                                                          * every conversion it made, by the step's operation; a cast step's is the graph's own) */
	pl->lowering_conversions++;
	pl->lowering_conv_by[tl_translating_at && tl_translating_at->op_name ? tl_translating_at->op_name : "?"]++;
}
struct Tr {
	Plan *pl;
	const sk_program *p;
	bool check;                    /* supports(): build into a scratch context, report the first problem */
	ggml_context *g;               /* graph tensors */
	ggml_context *w;               /* weights */
	ggml_context *in;              /* scalars and the plan's own small inputs (positions, masks) */
	ggml_context *lin;             /* the program's inputs (Plan::lctx) */
	std::vector<Val> v;
	std::vector<std::vector<Val>> res;   /* steps with several results */
	ggml_tensor *tp_last = nullptr;   /* (tp round 3) the last collective made: the next reads it too, so that ggml keeps their order on every device */
	std::vector<uint32_t> uses;   /* per step: its readers (steps and outputs of the program) */
	bool low16 = false;   /* (compiler 4) autocast's lower dtype is Float16 (sk_program_low_dtype(): a model of Float16 weights); else BFloat16 */
	std::vector<char> to_f32;     /* (compiler 4) per step: read only by a cast to Float32 (autocast's widening of a product read in Float32): a product writes Float32 */
	char why[300] = "";
	std::vector<std::string> lazy;   /* per step not made: why (it fails the program only where a value of it is needed) */
	bool float_qmm;   /* (Dev) */
	int own_tanh = 0;   /* (ternary round 4) where ggml's tanh is not Float32's on this device (tanh_exact()): 1 the plugin's kernel (ggml-cuda), 2 the series below |x| < 0.3 */
	std::map<std::string, ggml_tensor *> dq_made;   /* the weights dequantised for this plan's products, by their key */
	bool cpu;
	bool cuda;
	bool vulkan;
	bool metal;
	int prod_prec;    /* (Dev::precision, Dev::chunk_rows: product_class()) */
	int chunk_rows;
	std::set<std::string> guarded_one;   /* (round 85) indices of take() along an axis of 1 already guarded */
	std::map<int32_t, ggml_tensor *> setrows_ix;   /* (round 85) host-readable set_rows indices as Int32, once per step */
	std::map<int32_t, ggml_tensor *> argmax_own;   /* (round 85) per step x, the own argmax pass over it */
	std::set<int32_t> gdn_in_place;   /* (round 85) set_rows steps whose rows the gated delta rule advanced in the pool itself */

	/* (round 83) products of one activation with constant weights joined: x @ W1^T, x @ W2^T, ... (a linear attention's in_proj_qkv, z, b and a;
	 * an attention's q, k and v) as one product with the weights' rows one after another, joined once when the plan is made (the plan holds the
	 * joined weight, not the separate ones), each product a view of its rows. Weights read by nothing else, as the product would read them,
	 * of one dtype: Float16/BFloat16 ones widened to Float32 narrow where the precision allows it (see the product), else in Float32, and
	 * Float32 ones; the joined product exact where theirs would be (mul_mat_exact()). Whatever the rows, so that a model's plans (one row, a
	 * prefill's) hold the same joined weight. Not a GLU's gate and up where the program still has the GLU (ggml-cuda fuses those two
	 * products with their GLU in one kernel, for one row: sk_backend.own_steps keeps it from fusion there); at more rows libskein's fusion takes
	 * the GLU into a generated kernel and the two products are joined */
	struct Join { std::vector<uint32_t> steps; std::vector<int32_t> params; std::vector<int64_t> off; int64_t N = 0, K = 0; ggml_type type = GGML_TYPE_F32; int prec = 0; ggml_tensor *r = nullptr; };
	std::vector<Join> joins;
	std::map<uint32_t, size_t> join_of;   /* product step -> its join */
	std::map<std::tuple<const ggml_tensor *, size_t, int64_t>, ggml_tensor *> bf16_of_grad;   /* (compiler 4) a backward kernel's Float32-held BFloat16 value's one conversion for its products: (data, offset, elements) */
	/* (ternary round 8) the same for the plugin's own 4-bit AWQ products (matmul_nbits, ggml-cuda): of one activation, with the same K, scales'
	 * dtype (Float16) and zero points or none, weights read by nothing else: one product of the weights' rows one after another (one device copy,
	 * repacked once), each product a view of its rows. A model's gate and up, its q, k and v (and a linear attention's qkv and z) become one
	 * product each: fewer launches, the activation staged once. Only where the plugin's own product runs them whatever the rows (not at
	 * precision 'highest', where more than 4 rows go to ggml's), so that every plan of a model holds the same joined weight */
	struct NbJoin { std::vector<uint32_t> steps; std::vector<int64_t> off; int64_t N = 0, K = 0; ggml_tensor *r = nullptr; };
	std::vector<NbJoin> nbjoins;
	std::map<uint32_t, size_t> nbjoin_of;
	void join_products();

	/* guard(): per index use, what it is and, as a 1-d Float32, either its indices minus their clamped values (a few indices: nonzero where one
	 * is out of range) or the count of those out of range (many: one value) */
	struct Bad { ggml_tensor *t; std::string what; bool count; };
	std::vector<Bad> bad;

	/* indices that the graph computes (or that a device holds), as Float32 f, where an operation reads or writes rows by them: valid when lo <= f <= hi.
	 * The count of the invalid ones goes to a flag that the run reads back with its results (Plan::bad_index: a ValueError after the run, whose
	 * results are then not given), and the indices are clamped into range, so that no kernel reads or writes outside the tensor (ggml-cpu's get_rows
	 * aborts the process on one; the GPUs' kernels read and write out of bounds). Indices given as inputs in host memory are checked before the run
	 * as well (index_checks, slot_checks), with the index in the message */
	ggml_tensor *guard(ggml_tensor *f, double lo, double hi, const std::string &what)
	{
		ggml_tensor *c = ggml_clamp(g, ggml_scale(g, f, 1.0f), (float)lo, (float)hi);   /* (ggml_clamp() is in place: a copy, so that f stays whole) */
		if (!check || pl->step_ws) {   /* (the few kernels of a guard matter: a decode step has dozens of them; step_workspace() measures them too) */
			ggml_tensor *d = ggml_reshape_1d(g, ggml_sub(g, f, c), ggml_nelements(f));
			bool few = ggml_nelements(f) <= 64;
			bad.push_back({ few ? d : ggml_sum(g, ggml_step(g, ggml_abs(g, d))), what, !few });
		}
		return c;
	}

	/* the integer values a step computes in Float32 within 2^24 in magnitude; true for a step that computes none. The ranges: libskein's static
	 * analysis (sk_step.has_range: shapes, literal values, dtype bounds), computed again with the integer inputs and scalars of no range but
	 * their dtype's (a program's Int64 positions, a mask, x + 1) taken within a bound, the largest of 2^22, 2^20 .. 2^10 that proves the step
	 * (pos + i + accepted: 2^22; the sum of a mask of 19 tokens: 2^18; x * y: 2^12). Such an input or scalar is checked against the smallest
	 * bound a step needs when a run passes it (InSpec.bound, Plan::small_scalars: an error past it, never a rounded result; an input that
	 * comes as a ggml tensor on the device is read back for it) */
	static constexpr int NLEVELS = 7;   /* the bounds 2^(22 - 2 l) */
	std::vector<int32_t> rhas[NLEVELS];
	std::vector<int64_t> rlo[NLEVELS], rhi[NLEVELS];
	/* step k's values (at bound level l) are integers Float32 holds exactly: within 2^24 by the ranges, a constant it holds, or selections and
	 * negations of such values */
	bool exact_val(int l, int32_t k, int depth)
	{
		const sk_step &x = p->steps[k];
		if (rhas[l][k] == 1 && rlo[l][k] >= -((int64_t)1 << 24) && rhi[l][k] <= ((int64_t)1 << 24)) return true;
		if (x.kind != SK_STEP_OP || depth > 16) return false;
		switch (x.op) {
		case SKOP_FULL: return x.niv > 0 && (double)(float)x.iv[x.niv - 1] == (double)x.iv[x.niv - 1];
		case SKOP_RESHAPE: case SKOP_BROADCAST_TO: case SKOP_CONTIGUOUS: case SKOP_PERMUTE_DIMS: case SKOP_SLICE: case SKOP_FLIP: case SKOP_NEG: case SKOP_MAX:
		case SKOP_CLAMP: case SKOP_TAKE: return exact_val(l, x.operands[0], depth + 1);
		case SKOP_WHERE: return exact_val(l, x.operands[1], depth + 1) && exact_val(l, x.operands[2], depth + 1);
		case SKOP_MAXIMUM: return exact_val(l, x.operands[0], depth + 1) && exact_val(l, x.operands[1], depth + 1);
		default: return false;
		}
	}
	bool exact_ints(int32_t i)
	{
		const sk_step &s = p->steps[i];
		const int64_t lim = (int64_t)1 << 24;
		auto ints = [&](int32_t dt) { return dt >= 0 && dt != SK_BOOL && !is_floatish(dt) && dt != SK_FLOAT64 && !SK_DTYPE_IS_QUANT(dt); };
		std::vector<int32_t> need;   /* the steps whose values must be within 2^24 */
		bool reads_ints = false;
		for (uint32_t j = 0; j < s.noperands; j++) reads_ints = reads_ints || ints(p->steps[s.operands[j]].dtype);
		switch (s.op) {
		case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_NEG: case SKOP_SUM: case SKOP_PROD: case SKOP_MATMUL: case SKOP_FLOOR_DIVIDE:
		case SKOP_REMAINDER: case SKOP_FMOD: case SKOP_MAXIMUM: case SKOP_WHERE: case SKOP_BROADCAST_TO: case SKOP_ARANGE: case SKOP_CLAMP: case SKOP_SCATTER_ADD:
			/* (a selection or a negation, where, maximum, broadcast_to, clamp, neg, makes no rounded value: its operands' values, exact when they are) */
			if (ints(s.dtype) && s.op != SKOP_WHERE && s.op != SKOP_MAXIMUM && s.op != SKOP_BROADCAST_TO && s.op != SKOP_CLAMP && s.op != SKOP_NEG) need.push_back(i);
			/* fallthrough */
		case SKOP_LESS: case SKOP_EQUAL:
			if (!reads_ints) break;
			for (uint32_t j = 0; j < s.noperands; j++) {
				if (s.op == SKOP_WHERE && j == 0) continue;   /* (the condition) */
				if ((s.op == SKOP_BROADCAST_TO || s.op == SKOP_ARANGE) && j > 0) continue;   /* (dynamic dimensions and bounds) */
				if (s.op == SKOP_SCATTER_ADD && j == 1) continue;   /* (the indices: read as Int32) */
				if (ints(p->steps[s.operands[j]].dtype)) need.push_back(s.operands[j]);
			}
			break;
		default: break;
		}
		if (need.empty()) return true;
		bool have = host->struct_size >= offsetof(sk_host_api, value_ranges) + sizeof host->value_ranges && host->value_ranges;
		for (int l = 0; l < NLEVELS; l++) {
			int64_t bound = (int64_t)1 << (22 - 2 * l);
			if (rhas[l].empty()) {
				rhas[l].resize(p->nsteps); rlo[l].resize(p->nsteps); rhi[l].resize(p->nsteps);
				if (have) {   /* (0.1.0-beta1) a captured integer tensor on one of ggml's own devices: its values from its host copy (param_bytes()) */
					std::vector<DLManagedTensorVersioned> hm;
					std::vector<const DLManagedTensorVersioned *> hp(p->params, p->params ? p->params + p->nparams : p->params);
					sk_program pc = *p;
					hm.reserve(p->nsteps);
					for (uint32_t q = 0; p->params && q < p->nsteps; q++) {
						const sk_step &ps = p->steps[q];
						if (ps.kind != SK_STEP_PARAM || ps.index < 0 || (uint32_t)ps.index >= p->nparams || !ints(ps.dtype) || !param_gt(p, (int32_t)q)) continue;
						const uint8_t *hb = param_bytes(p, (int32_t)q);
						if (!hb) continue;
						hm.push_back(*p->params[ps.index]);
						hm.back().dl_tensor.data = (void *)hb;
						hm.back().dl_tensor.byte_offset = 0;
						hm.back().dl_tensor.device = { kDLCPU, 0 };
						hm.back().dl_tensor.strides = nullptr;
						hp[ps.index] = &hm.back();
					}
					pc.params = hp.data();
					host->value_ranges(&pc, bound, rhas[l].data(), rlo[l].data(), rhi[l].data());
				}
			}
			bool ok = true, assumed = false;
			for (int32_t k : need) {
				bool own = k == i;
				const sk_step &x = p->steps[k];
				/* (an operand that wrapped: its dtype's values, within 2^24 for the narrow integers) */
				bool narrow = x.dtype == SK_INT8 || x.dtype == SK_UINT8 || x.dtype == SK_INT16 || x.dtype == SK_UINT16 || x.dtype == SK_INT4 || x.dtype == SK_UINT4 || x.dtype == SK_INT2 || x.dtype == SK_UINT2;
				if (!own && rhas[l][k] == 2 && narrow) continue;
				if (!own && exact_val(l, k, 0)) { assumed = true; continue; }   /* (values Float32 holds exactly however large: an argmax's sentinel -2^31, its negation) */
				if (!(rhas[l][k] == 1 || (own && rhas[l][k] == 2)) || rlo[l][k] < -lim || rhi[l][k] > lim) { ok = false; break; }
				if (!((x.has_range == 1 || (own && x.has_range == 2)) && x.lo >= -lim && x.hi <= lim)) assumed = true;
			}
			if (!ok) continue;
			if (assumed && pl) {   /* the inputs and scalars of no range it reads, through integer steps: checked against this bound */
				std::vector<int32_t> todo(need.begin(), need.end());
				std::set<int32_t> seen;
				while (!todo.empty()) {
					int32_t k = todo.back(); todo.pop_back();
					if (!seen.insert(k).second) continue;
					const sk_step &x = p->steps[k];
					bool open = x.has_range == 1 && (x.lo <= INT32_MIN || x.hi >= INT32_MAX);
					if (x.kind == SK_STEP_INPUT) { if (open) for (InSpec &is : pl->ins) if (is.step == k && (!is.bound || bound < is.bound)) is.bound = bound; continue; }
					if (x.kind == SK_STEP_OP && x.op == SKOP_CONSTANT) { if (open) { auto it = pl->small_scalars.find(x.index); if (it == pl->small_scalars.end() || bound < it->second) pl->small_scalars[x.index] = bound; } continue; }
					if (x.kind != SK_STEP_OP) continue;
					for (uint32_t j = 0; j < x.noperands; j++) if (ints(p->steps[x.operands[j]].dtype) || p->steps[x.operands[j]].dtype == SK_BOOL) todo.push_back(x.operands[j]);
				}
			}
			return true;
		}
		return false;
	}

	bool tp_collective(uint32_t i, const sk_step &s);
	bool no(const char *fmt, ...) __attribute__((format(printf, 2, 3)))
	{
		if (!why[0]) { va_list ap; va_start(ap, fmt); vsnprintf(why, sizeof why, fmt, ap); va_end(ap); }
		return false;
	}

	/* the ggml shape (reversed) of a step */
	bool ne_of(const sk_step &s, int64_t ne[4])
	{
		for (int k = 0; k < 4; k++) ne[k] = 1;
		if (s.ndim < 0 || s.ndim > SK_MAX_NDIM) return no("a value of %d dimensions", s.ndim);
		for (int i = 0; i < s.ndim; i++) { if (s.dims[i] < 0) return no("an unknown dimension"); if (s.ndim - 1 - i < 4) ne[s.ndim - 1 - i] = s.dims[i]; }
		for (int i = 0; i < s.ndim - 4; i++) ne[3] *= s.dims[i];   /* (more than 4 dimensions: the outermost as one, five_ok()) */
		/* (archs round, issue #27) a value an operation computes of 2^31 elements or more: ggml's kernels (copies, dequantisation, get_rows, the batched products) index their
		 * elements with 32 bits, and ran such a value to NaN or an illegal memory access (Qwen4-35B-A3B: T * k expert matrices gathered and dequantised, from 256 tokens). Refused
		 * here, for every operation that makes a value (views of a held one, and what is held, as a weight of any size, are not made) */
		if (s.kind == SK_STEP_OP && s.op != SKOP_RESHAPE && s.op != SKOP_PERMUTE_DIMS && s.op != SKOP_SLICE && !(&s >= p->steps && &s < p->steps + p->nsteps && unmade_gather((uint32_t)(&s - p->steps))))
			return !too_many(s);
		return true;
	}
	/* (cleanup) the 2^31 refusal of a value made: true, the reason in why, where it has that many elements */
	bool too_many(const sk_step &s)
	{
		double n = 1;
		for (int i = 0; i < s.ndim; i++) n *= (double)s.dims[i];
		if (n < 2147483648.0) return false;
		no("a value of %.0f elements (%d dimensions): ggml's kernels index a tensor's elements with 32 bits, which holds up to 2^31 - 1", n, s.ndim);
		return true;
	}
	/* (cleanup) step i is a gather the lowering never makes: a take, or its cast, that only indexed products read (through the permute: mul_mat_id_of()
	 * on this plan's device). Its size is then no value's (Qwen4-35B-A3B's T x k chosen experts of 512 tokens: 6.4e9 elements, read where they are) */
	bool unmade_gather(uint32_t i)
	{
		const sk_step &s = p->steps[i];
		auto op = [&](int32_t k, int o) { return k >= 0 && p->steps[k].kind == SK_STEP_OP && p->steps[k].op == o; };
		const bool cast = op((int32_t)i, SKOP_CAST) && op(s.operands[0], SKOP_TAKE);
		if (!cast && !op((int32_t)i, SKOP_TAKE)) return false;
		bool any = false;
		for (uint32_t j = i + 1; j < p->nsteps; j++)
			for (uint32_t o = 0; o < p->steps[j].noperands; o++) {
				if (p->steps[j].operands[o] != (int32_t)i) continue;
				any = true;
				if (!cast && op((int32_t)j, SKOP_CAST)) { if (!unmade_gather(j)) return false; continue; }
				if (!op((int32_t)j, SKOP_PERMUTE_DIMS)) return false;
				for (uint32_t q = j + 1; q < p->nsteps; q++)
					for (uint32_t r = 0; r < p->steps[q].noperands; r++) if (p->steps[q].operands[r] == (int32_t)j && (r != 1 || !mul_mat_id_of(p, q, pl->dev))) return false;
			}
		return any;
	}
	/* a value of more than 4 dimensions is held as 4, its outermost (all but the last 3) merged (the same memory): only steps that do not tell
	 * those apart read or make one (reshapes, casts, concat along an inner axis, elementwise operations and broadcasts, their operands broadcast
	 * to the whole shape first: bcast_nd()), and those that rearrange them themselves (permute: one axis moved at a time; sum, max and prod:
	 * the reduced axes moved innermost; slice and flip: one axis at a time) */
	bool five_ok(const sk_step &s)
	{
		bool any = s.ndim > 4;
		for (uint32_t j = 0; j < s.noperands; j++) any = any || p->steps[s.operands[j]].ndim > 4;
		if (!any || s.kind != SK_STEP_OP) return true;
		switch (s.op) {
		case SKOP_RESHAPE: case SKOP_CONTIGUOUS: case SKOP_CAST: case SKOP_PERMUTE_DIMS: case SKOP_SUM: case SKOP_MAX: case SKOP_PROD: case SKOP_FULL: case SKOP_SLICE:
		case SKOP_FLIP: return true;
		case SKOP_PAD:   /* (widths on the 3 inner axes only: the merged ones kept) */
			for (int a = 0; a <= s.ndim - 4; a++) if (s.iv[2 * a] || s.iv[2 * a + 1]) return false;
			return true;
		case SKOP_CONCAT: return s.ndim > 4 && s.iv[0] >= s.ndim - 3;
		case SKOP_UPDATE_SLICE: {   /* (the merged axes whole: written from 0, the values as large) */
			const sk_step &x = p->steps[s.operands[0]], &vs = p->steps[s.operands[1]];
			if (s.ndim <= 4 || vs.ndim != s.ndim) return false;
			for (int a = 0; a < s.ndim; a++) if (s.iv[2 * a + 1] || (a <= s.ndim - 4 && (s.iv[2 * a] != 0 || vs.dims[a] != x.dims[a]))) return false;
			return true;
		}
		case SKOP_MATMUL:   /* (batches of more than 2 axes: each operand's merged axes the result's, or all 1; ggml broadcasts the third) */
			for (uint32_t j = 0; j < 2; j++) {
				const sk_step &x = p->steps[s.operands[j]];
				if (x.ndim < 2) return false;
				int off = s.ndim - x.ndim;
				bool same = true, ones = true;
				for (int a = 0; a < s.ndim - 3; a++) { int64_t d = a - off >= 0 ? x.dims[a - off] : 1; same = same && d == s.dims[a]; ones = ones && d == 1; }
				if (!same && !ones) return false;
			}
			return true;
		SKOP_CASES_UNARY_FLOAT case SKOP_BROADCAST_TO: case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_DIV: case SKOP_POW: case SKOP_MAXIMUM: case SKOP_LESS: case SKOP_EQUAL: case SKOP_FLOOR_DIVIDE: case SKOP_REMAINDER: case SKOP_FMOD: case SKOP_WHERE:
			if (s.ndim <= 4) return false;
			return true;   /* (an operand that does not tile the merged axes: broadcast first, bcast_nd()) */
		default: return false;
		}
	}
	/* operand x (step k, held as t) broadcast to s's shape (more than 4 dimensions), held as s is: each run of axes where x has 1 and s more, one
	 * repeat of the 3 groups [before, the run, after] */
	ggml_tensor *bcast_nd(ggml_tensor *t, int32_t k, const sk_step &s, const int64_t ne[4])
	{
		const sk_step &x = p->steps[k];
		const int n = s.ndim, off = n - x.ndim;
		std::vector<int64_t> cur((size_t)n);
		for (int a = 0; a < n; a++) cur[(size_t)a] = a - off >= 0 ? x.dims[a - off] : 1;
		auto prod = [&](int lo, int hi) { int64_t q = 1; for (int a = lo; a < hi; a++) q *= cur[(size_t)a]; return q; };
		ggml_tensor *r = cont(t->type == GGML_TYPE_I32 ? f32(t) : t);   /* (ggml-cuda repeats no I32; an elementwise operation reads integers as Float32 anyway) */
		for (int a = 0; a < n; a++) {
			if (cur[(size_t)a] == s.dims[a]) continue;
			int b = a;
			while (b < n && cur[(size_t)b] != s.dims[b]) b++;   /* (x's 1s against s's sizes) */
			int64_t B = prod(0, a), A = prod(b, n), R = 1;
			for (int q = a; q < b; q++) { R *= s.dims[q]; cur[(size_t)q] = s.dims[q]; }
			int64_t tn[4] = { A, R, B, 1 };
			r = rep(ggml_reshape_3d(g, r, A, 1, B), shape_tmpl(tn));
			a = b - 1;
		}
		return ggml_reshape_4d(g, r, ne[0], ne[1], ne[2], ne[3]);
	}

	std::map<ggml_tensor *, ggml_tensor *> as_f32;   /* one Float32 copy of a value, whatever reads it */
	/* (compiler 4) the values rounded to BFloat16 or Float16 whose Float32 readers read the Float32 before the rounding (as_dt(), widen round 6),
	 * and the view each of those readers reads it through (f32()), which twins_stored() points at the rounded value where it is stored */
	std::set<ggml_tensor *> twins;
	std::map<ggml_tensor *, ggml_tensor *> twin_view;
	std::map<std::pair<ggml_tensor *, bool>, ggml_tensor *> signed_sin;   /* rope: the sin table with the signs of rot(x) ([-sin1, sin2], or -sin on the first of
	                                                                         * each pair), once for every layer that reads it */
	std::map<ggml_tensor *, int32_t> param_of;
	std::set<ggml_tensor *> heads_t;   /* results in LAYOUT_HEADS_T */
	std::set<int32_t> pool_heads_t;    /* set_rows steps that write a slot pool held in LAYOUT_HEADS_T (gated_delta_rule's states) */   /* the weights (Float16, BFloat16): their step */
	/* tanh of a Float32 value: ggml's, or where ggml's is not Float32's (own_tanh) the plugin's kernel (ggml-cuda) or the series for small values */
	ggml_tensor *tanh_of(ggml_tensor *x)
	{
		if (!own_tanh || x->type != GGML_TYPE_F32) return ggml_tanh(g, x);
		if (own_tanh == 2) {
			/* ggml-vulkan's tanh (the RTX 3090's, ggml 1.0): its exp form cancels for small |x| (0 at 1e-30, 15 ulp at 0.1, 0.7 ulp at 0.3):
			 * below |x| = 0.3 tanh's odd series to x^11 (the next term is 0.0036 x^13, 2e-9 of tanh at 0.3), ggml's above */
			x = cont(x);
			ggml_tensor *x2 = ggml_mul(g, x, x);
			ggml_tensor *p = ggml_scale_bias(g, x2, -1382.0f / 155925.0f, 62.0f / 2835.0f);   /* Horner in x^2: c11, c9, c7, c5, c3, 1 */
			for (float ck : { -17.0f / 315.0f, 2.0f / 15.0f, -1.0f / 3.0f, 1.0f }) p = ggml_scale_bias(g, ggml_mul(g, p, x2), 1.0f, ck);
			p = ggml_mul(g, x, p);
			ggml_tensor *small = ggml_step(g, ggml_scale_bias(g, ggml_abs(g, x), -1.0f, 0.3f));   /* 1 where |x| < 0.3 */
			int64_t ne[4] = { x->ne[0], x->ne[1], x->ne[2], x->ne[3] };
			pl->tanh_own_used = true;
			return select(small, p, ggml_tanh(g, x), ne);
		}
		ggml_tensor *args[1] = { ggml_is_contiguous(x) ? x : ggml_cont(g, x) };
		pl->own_ops = true;
		pl->tanh_own_used = true;
		return ggml_custom_4d(g, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3], args, 1, own_op_cpu, 1, &tanh_own);
	}
	/* (compiler 4, autocast) a contiguous value between Float32 and BFloat16 on ggml-cuda: the plugin's vectorised conversion (VIS_TO_BF16, which
	 * fuse_bf16_casts() may let another node write; VIS_TO_F32), where ggml's element copy runs at a fraction of the memory's bandwidth. nullptr: not such */
	ggml_tensor *own_convert(ggml_tensor *t, ggml_type to)
	{
#ifdef SKEIN_GGML_CUDA_KERNELS
		const bool down = t->type == GGML_TYPE_F32 && to == GGML_TYPE_BF16, up = t->type == GGML_TYPE_BF16 && to == GGML_TYPE_F32;
		if (!cuda || (!down && !up) || ggml_nelements(t) / 4 >= (int64_t)UINT32_MAX * 256) return nullptr;
		/* (a transposed or permuted view of contiguous bytes, a value read by dW's product: its bytes converted in their own order, the view taken again) */
		if ((t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_PERMUTE) && t->src[0] && ggml_is_contiguous(t->src[0]) && ggml_nelements(t->src[0]) == ggml_nelements(t)) {
			ggml_tensor *c = own_convert(t->src[0], to);
			if (!c) return nullptr;
			if (t->op == GGML_OP_TRANSPOSE) return ggml_transpose(g, c);
			const int32_t *ax = (const int32_t *)t->op_params;
			return ggml_permute(g, c, ax[0], ax[1], ax[2], ax[3]);
		}
		/* (compiler 4) a view whose strides are a reordering of a dense block's (an attention gradient's dv, [D, S, Hk, B] of the bytes [D, Hk,
		 * S, B]; stored as BFloat16 since 070b8337): the block converted in its bytes' order, the same view of the result. A copy first was one
		 * more pass and a view copy (attention_grad_views.phpt, Hq 9 against Hk 3) */
		if (!ggml_is_contiguous(t) && t->op == GGML_OP_VIEW && t->view_src && ggml_is_contiguous(t->view_src) && t->nb[0] == ggml_type_size(t->type)) {
			const size_t es = ggml_type_size(t->type);
			int ax[4] = { 0, 1, 2, 3 };
			std::sort(ax, ax + 4, [&](int a, int b) { return t->nb[a] != t->nb[b] ? t->nb[a] < t->nb[b] : a < b; });
			size_t want = es;
			bool dense = true;
			for (int k = 0; k < 4 && dense; k++) { if (t->ne[ax[k]] > 1) { dense = t->nb[ax[k]] == want; want *= (size_t)t->ne[ax[k]]; } }
			if (dense && t->view_offs + want <= ggml_nbytes(t->view_src) && t->view_offs % es == 0) {
				ggml_tensor *flat = ggml_view_1d(g, t->view_src, ggml_nelements(t), t->view_offs);
				ggml_tensor *c = own_convert(flat, to);
				if (!c) return nullptr;
				const size_t ts = ggml_type_size(to);
				return ggml_view_4d(g, c, t->ne[0], t->ne[1], t->ne[2], t->ne[3], t->nb[1] / es * ts, t->nb[2] / es * ts, t->nb[3] / es * ts, 0);
			}
		}
		if (!ggml_is_contiguous(t)) return nullptr;
		ggml_tensor *&made = convert_made[{ t, to }];   /* (a value read by two products, dy by dx's and dW's: converted once) */
		if (made) return made;
		VisOp cv;
		cv.kind = down ? VIS_TO_BF16 : VIS_TO_F32; cv.N = ggml_nelements(t);
		pl->vis_ops.push_back(cv);
		pl->own_ops = true;
		ggml_tensor *a1[1] = { t };
		return made = ggml_custom_4d(g, to, t->ne[0], t->ne[1], t->ne[2], t->ne[3], a1, 1, own_op_cpu, 1, &pl->vis_ops.back());
#else
		(void)t; (void)to;
		return nullptr;
#endif
	}
	ggml_tensor *f32(ggml_tensor *t)
	{
		if (t->type == GGML_TYPE_F32) return t;
		if ((t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F16) && !param_of.count(t->view_src ? t->view_src : t)) typed_note(check, pl);   /* (a weight's is made once, with the plan) */
		ggml_tensor *&c = as_f32[t];
		if (c && twins.count(t)) { ggml_tensor *&tw = twin_view[t]; if (!tw) tw = ggml_view_4d(g, c, c->ne[0], c->ne[1], c->ne[2], c->ne[3], c->nb[1], c->nb[2], c->nb[3], 0); return tw; }
		if (c) return c;
		if (t->view_src && param_of.count(t->view_src) && ggml_is_contiguous(t) && ggml_nbytes(t) == ggml_nbytes(t->view_src) && !t->view_offs)   /* a reshape of a weight */
			return c = ggml_reshape_4d(g, f32(t->view_src), t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
		auto pw = param_of.find(t);
		const uint8_t *b = pw == param_of.end() ? nullptr : param_bytes(p, pw->second);
		if (pw != param_of.end() && (b || check)) {   /* a weight in host memory: converted once, when the plan is made */
			int64_t n = ggml_nelements(t), ne[4] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
			/* (compiler round 7) a weight on one of ggml's devices: b points into its host copy, which the fill keeps; it is named by the device
			 * tensor's serial number, as converted() names it (the copy's address names nothing once the tensor is gone) */
			std::shared_ptr<std::vector<uint8_t>> fetched = param_host_keep(p, pw->second);
			GT *fg = fetched ? param_gt(p, pw->second) : nullptr;
			char key[64];
			if (fg) snprintf(key, sizeof key, "f32:gt%" PRIu64, fg->serial); else snprintf(key, sizeof key, "f32:%p", (const void *)b);
			bool made = have_weight(GGML_TYPE_F32, ne, key);
			HostFill f;
			if (!made) f = [n, b, fetched, half = t->type == GGML_TYPE_F16](uint8_t *d) { par_for(n, 1, [&](int64_t lo, int64_t hi) {
				for (int64_t q = lo; q < hi; q++) {
					float x = half ? ggml_fp16_to_fp32(((const ggml_fp16_t *)b)[q]) : ggml_bf16_to_fp32(((const ggml_bf16_t *)b)[q]);
					memcpy(d + 4 * q, &x, 4);
				}
			}); };
			return c = host_weight(GGML_TYPE_F32, ne, std::move(f), key);
		}
		if (cuda && own_kernels && t->type == GGML_TYPE_Q8_0 && t->op == GGML_OP_CPY && t->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(t->src[0]) && ggml_is_contiguous(t)) {
			/* (ternary round 2) the Q8_1 cast (ggml_cast to Q8_0 of a Float32 value) dequantised: one kernel of ggml's arithmetic, not the copy to Q8_0
			 * (a thread a block of 32) and get_rows (7.5 + 2.9 ms of Llama 3.1 8B's prefill of 512, before MMQ's Q4_K products) */
			ggml_tensor *args[1] = { t->src[0] };
			pl->own_ops = true;
			return c = ggml_custom_4d(g, GGML_TYPE_F32, t->ne[0], t->ne[1], t->ne[2], t->ne[3], args, 1, own_op_cpu, 1, &q8_round_own);
		}
		if (ggml_is_quantized(t->type) && ggml_is_contiguous(t)) {   /* a quantised activation (Q8_1 as Q8_0) dequantised by get_rows of every row: ggml-cuda's
		                                                               * copy from a block type is a slow generic kernel (3.7 ms for 512 x 17408), its get_rows a fast one */
			int64_t rows = ggml_nelements(t) / t->ne[0];
			ggml_tensor *ix = runs(ggml_cast(g, ggml_arange(g, 0.0f, (float)rows, 1.0f), GGML_TYPE_I32));
			if (ggml_tensor *r = ix ? runs(get_rows(g, ggml_reshape_2d(g, t, t->ne[0], rows), ix)) : nullptr)
				return c = ggml_reshape_4d(g, r, t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
		}
		if (ggml_tensor *o = own_convert(t, GGML_TYPE_F32)) return c = o;
		return c = ggml_cast(g, t, GGML_TYPE_F32);
	}
	/* a NaN of the bits 0x7fc00000, made on the host (arithmetic on a GPU makes 0x7fffffff), [1]: one per plan */
	ggml_tensor *qnan_ = nullptr;
	ggml_tensor *qnan()
	{
		if (qnan_) return qnan_;
		int64_t one[4] = { 1, 1, 1, 1 };
		HostBytes nb(4);
		uint32_t q = 0x7fc00000u;
		memcpy(nb.data(), &q, 4);
		return qnan_ = host_weight(GGML_TYPE_F32, one, std::move(nb));
	}
	ggml_tensor *as_dt(ggml_tensor *t, int dt)
	{
		if (dt == SK_BOOL) return f32(t);   /* (Bool values are held as Float32 0 and 1) */
		ggml_type gt_ = gtype(dt);
		if (t->type == gt_) return t;
		if (t->type == GGML_TYPE_I32 && gt_ != GGML_TYPE_F32) t = ggml_cast(g, t, GGML_TYPE_F32);   /* (Int32 to Float16: through Float32, exact to 2^24; ggml-cpu aborts on the direct copy) */
		if (gt_ == GGML_TYPE_BF16 && t->type == GGML_TYPE_F32 && !cpu && !cuda) {   /* (a GPU's NaN, 0x7fffffff, rounded to BFloat16 by ggml-vulkan's shaders,
			* (u + 0x7fff + 1) >> 16, is -0 (round 56): NaN made 0x7fc00000 first, from the host (arithmetic would make it 0x7fffffff again), copied
			* into place by select()'s get_rows) */
			int64_t tne[4] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
			t = select(nan01(t), qnan(), t, tne);
		}
		if (t->type == gt_) return t;
		if (t->type == GGML_TYPE_F32 && (gt_ == GGML_TYPE_BF16 || gt_ == GGML_TYPE_F16)) typed_note(check, pl);
		ggml_tensor *r = own_convert(t, gt_);
		if (!r) r = ggml_cast(g, t, gt_);
		/* (compiler 4: only while no reader reads the rounded value's bytes; one that does makes it the rounded value for every reader:
		 * twins_stored()) */
		/* (widen round 6) under fused_kernels a Float32 value rounded to Float16 or BFloat16 is read back by the readers that compute in Float32 as
		 * it was, not rounded: a chain of element-wise operations keeps Float32 between its steps, as a fused kernel does (torch.compile's), and the
		 * rounding is made only where a value is kept or read in its dtype. SmolLM2-135M's BFloat16 step at 4,096 tokens spent 135 ms of 722 in
		 * the conversions there and back */
		if (t->type == GGML_TYPE_F32 && (gt_ == GGML_TYPE_BF16 || gt_ == GGML_TYPE_F16) && p->fused_kernels > 0 && as_f32.emplace(r, t).second) twins.insert(r);
		return r;
	}
	/* (ternary round 10) t as a 2-dimensional view [n, rows]: its first dimensions contiguous (n elements), the others one sequence of rows a
	 * stride apart (a joined product's rows of one of its products), at most n_max elements a row (0: as many as contiguous); nullptr where it is not that */
	ggml_tensor *as_rows(ggml_tensor *t, int64_t n_max = 0)
	{
		const size_t es = ggml_type_size(t->type);
		if (ggml_blck_size(t->type) != 1 || t->nb[0] != es) return nullptr;
		int d = 1;
		int64_t n = t->ne[0];
		while (d < 4 && (t->ne[d] == 1 || (t->nb[d] == (size_t)n * es && (!n_max || n * t->ne[d] <= n_max)))) n *= t->ne[d++];
		if (n_max && n != n_max) return nullptr;
		int64_t rows = 1;
		size_t stride = 0;
		for (int e = d; e < 4; e++) {
			if (t->ne[e] == 1) continue;
			if (rows == 1) stride = t->nb[e];
			else if (t->nb[e] != stride * (size_t)rows) return nullptr;
			rows *= t->ne[e];
		}
		return ggml_view_2d(g, t, n, rows, rows > 1 ? stride : (size_t)n * es, 0);
	}
	ggml_tensor *cont(ggml_tensor *t)
	{
		if (ggml_is_contiguous(t)) return t;
		if (ggml_tensor *r = cuda ? cont_transposed(t) : nullptr) return r;
		return ggml_cont(g, t);
	}
	/* a contiguous copy of t (ggml_cont's: never t itself), by the tiled transpose where it is one */
	ggml_tensor *copy(ggml_tensor *t)
	{
		if (ggml_tensor *r = cuda && !ggml_is_contiguous(t) ? cont_transposed(t) : nullptr) return r;
		return ggml_cont(g, t);
	}
	/* (compiler 4) t, a reshape or copy of a view (through reshapes and copies), as a view of the view's bytes in t's shape where the strides allow
	 * it (numpy's reshape without a copy: t's axes each one run of the view's axes merged, or a part of one); t itself where it is a view; else
	 * nullptr. A copy of it is then not needed by a reader that takes the view (the concat of adjacent views) */
	ggml_tensor *restrided(ggml_tensor *t)
	{
		ggml_tensor *x = t;
		while (x->op == GGML_OP_RESHAPE || x->op == GGML_OP_CONT) x = x->src[0];
		if (!x->view_src || x->type != t->type) return nullptr;
		if (x == t) return t;
		int64_t xn[4], xb[4], tn[4] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] }, tb[4];
		int nx = 0;
		for (int a = 0; a < 4; a++) if (x->ne[a] != 1) { xn[nx] = x->ne[a]; xb[nx] = (int64_t)x->nb[a]; nx++; }
		int i = 0;
		int64_t used = 1;   /* (of the view's axis i: the elements taken by t's axes so far, a factor of it) */
		for (int a = 0; a < 4; a++) {
			int64_t m = tn[a];
			tb[a] = a ? tb[a - 1] * tn[a - 1] : (int64_t)ggml_type_size(t->type);
			if (m == 1) continue;
			if (i >= nx) return nullptr;
			tb[a] = xb[i] * used;
			while (m > 1) {
				if (i >= nx) return nullptr;
				const int64_t rem = xn[i] / used;
				if (rem % m == 0) { used *= m; m = 1; }
				else if (m % rem == 0) {   /* (this axis and the next, adjacent in memory) */
					m /= rem;
					if (i + 1 >= nx || xb[i + 1] != xb[i] * xn[i]) return nullptr;
					i++; used = 1;
				} else return nullptr;
			}
			if (used == xn[i]) { i++; used = 1; }
		}
		if (i != nx) return nullptr;
		return ggml_view_4d(g, x->view_src, tn[0], tn[1], tn[2], tn[3], (size_t)tb[1], (size_t)tb[2], (size_t)tb[3], x->view_offs);
	}
	ggml_tensor *attn_view(ggml_tensor *t, int64_t lay[3], ggml_type type = GGML_TYPE_F32)   /* (compiler 4, autocast: or BFloat16, type) */
	{
		ggml_tensor *c = t && t->op == GGML_OP_CONT ? t->src[0] : t;
		const size_t es = ggml_type_size(type);
		if (!c || c->type != type || c->nb[0] != es || memcmp(c->ne, t->ne, sizeof c->ne)) return nullptr;
		for (int a = 1; a < 4; a++) if (c->nb[a] % (2 * es)) return nullptr;
		if (c->view_offs % (2 * es)) return nullptr;
		lay[0] = (int64_t)(c->nb[3] / es); lay[1] = (int64_t)(c->nb[2] / es); lay[2] = (int64_t)(c->nb[1] / es);
		return c;
	}
#ifdef SKEIN_GGML_CUDA_KERNELS
	/* (compiler 4, autocast) the add of a BFloat16 product (autocast's, VIS_MATMUL writing BFloat16) and a bias of its rows or a value of its size,
	 * that nothing else reads: the product's epilogue (cuBLASLt's, as PyTorch's addmm under autocast), where it was the product widened, a
	 * Float32 add and a rounding again, or a generated kernel per slice of the sum (a fused qkv product's q, k and v: no longer views of one value,
	 * so attention's gradient could not write them packed). The step is the backend's own (own_step: no generated kernel takes it).
	 * nullptr: not such an add (fuse_matmul_adds() takes the Float32 ones after the translation) */
	ggml_tensor *bf16_epilogue_add(uint32_t i, const int64_t ne[4])
	{
		const sk_step &s = p->steps[i];
		if (!cuda || !pl->own_ops || s.dtype != SK_BFLOAT16 || s.noperands != 2) return nullptr;
		for (int side = 0; side < 2; side++) {
			int32_t k = s.operands[side];
			bool alone = uses[k] == 1;
			while (alone && p->steps[k].kind == SK_STEP_OP && p->steps[k].op == SKOP_RESHAPE) { k = p->steps[k].operands[0]; alone = uses[k] == 1; }
			if (!alone || p->steps[k].kind != SK_STEP_OP || p->steps[k].op != SKOP_MATMUL || !v[k].t) continue;
			ggml_tensor *m = v[k].t, *pv = v[s.operands[side]].t, *q = v[s.operands[1 - side]].t;
			while (m && m->op == GGML_OP_RESHAPE && m->src[0]) m = m->src[0];   /* (the product's own node: own_matmul gives it reshaped) */
			if (!own_op(m) || m->type != GGML_TYPE_BF16 || !q || !pv || !ggml_is_contiguous(pv) || ggml_nelements(pv) != ggml_nelements(m)) continue;
			VisOp *mo = nullptr;
			for (VisOp &x : pl->vis_ops) if ((const void *)&x == custom_params(m).userdata) mo = &x;
			if (!mo || mo->kind != VIS_MATMUL || !mo->out16 || mo->mm_bias || mo->mm_acc || mo->mm_batch > 1) continue;
			const int64_t pn = ne[0] * ne[1] * ne[2] * ne[3];
			if (pn != ggml_nelements(m)) continue;
			const bool bias = ggml_nelements(q) == mo->O && ne[0] == mo->O && (q->type == GGML_TYPE_F32 || q->type == GGML_TYPE_BF16);
			const bool acc = !bias && ggml_nelements(q) == pn && q->ne[0] == ne[0] && q->type == GGML_TYPE_BF16;
			if (!bias && !acc) continue;
			int js = GGML_MAX_SRC - 1;
			while (js >= 0 && !m->src[js]) js--;
			if (++js >= GGML_MAX_SRC) continue;
			m->src[js] = cont(q);
			(bias ? mo->mm_bias : mo->mm_acc) = js;
			own_step((int32_t)i);
			if (!check) pl->matmul_adds++;
			return ggml_reshape_4d(g, m, ne[0], ne[1], ne[2], ne[3]);
		}
		return nullptr;
	}
#endif
#ifdef SKEIN_GGML_CUDA_KERNELS
	/* (compiler 4) a pointwise epilogue: the Float32 add of a plugin kernel's result that nothing else reads and another value of its size, added
	 * as the kernel writes its result (VisOp.epi_add), as Inductor fuses pointwise consumers into its reductions. The other value as it lies:
	 * Float32, or the BFloat16 value under an own widening (autocast's gradient of a product), read in BFloat16. The step is the backend's own
	 * (own_step: no generated kernel takes it). The kernels that take one: epi_takes(). nullptr: not such an add */
	static bool epi_takes(const VisOp &o) { return o.kind == VIS_LAYER_NORM_GRAD; }
	ggml_tensor *epilogue_add(uint32_t i, const int64_t ne[4])
	{
		const sk_step &s = p->steps[i];
		if (!cuda || !pl->own_ops || s.dtype != SK_FLOAT32 || s.noperands != 2) return nullptr;
		const int64_t pn = ne[0] * ne[1] * ne[2] * ne[3];
		for (int side = 0; side < 2; side++) {
			const int32_t k = s.operands[side];
			if (uses[k] != 1 || !v[k].t || !v[s.operands[1 - side]].t) continue;
			ggml_tensor *m = v[k].t;
			while (m && (m->op == GGML_OP_RESHAPE || (m->op == GGML_OP_VIEW && m->view_offs == 0)) && m->src[0]) m = m->src[0];
			if (!own_op(m) || m->type != GGML_TYPE_F32) continue;
			VisOp *mo = nullptr;
			for (VisOp &x : pl->vis_ops) if ((const void *)&x == custom_params(m).userdata) mo = &x;
			if (!mo || !epi_takes(*mo) || mo->epi_add || mo->N * mo->D != pn || ggml_nelements(v[k].t) != pn || !ggml_is_contiguous(v[k].t)) continue;
			ggml_tensor *q = v[s.operands[1 - side]].t;
			bool q16 = false;
			if (own_op(q) && q->src[0] && q->src[0]->type == GGML_TYPE_BF16 && ggml_is_contiguous(q->src[0])) {   /* (an own widening: its BFloat16 value) */
				for (VisOp &x : pl->vis_ops) if ((const void *)&x == custom_params(q).userdata && x.kind == VIS_TO_F32) { q = q->src[0]; q16 = true; }
			}
			if ((!q16 && q->type != GGML_TYPE_F32) || !ggml_is_contiguous(q) || ggml_nelements(q) != pn) continue;
			bool reads_m = false;   /* (the addend made from the kernel's result: no) */
			{
				std::vector<const ggml_tensor *> st{ q };
				std::unordered_set<const ggml_tensor *> seen;
				while (!st.empty() && !reads_m) {
					const ggml_tensor *t = st.back(); st.pop_back();
					if (!t || !seen.insert(t).second) continue;
					reads_m = t == m;
					for (int j = 0; j < GGML_MAX_SRC; j++) st.push_back(t->src[j]);
				}
			}
			if (reads_m) continue;
			int js = GGML_MAX_SRC - 1;
			while (js >= 0 && !m->src[js]) js--;
			if (++js >= GGML_MAX_SRC) continue;
			m->src[js] = q;
			mo->epi_add = js; mo->epi16 = q16;
			own_step((int32_t)i);
			if (!check) pl->epilogue_adds++;
			return ggml_reshape_4d(g, v[k].t, ne[0], ne[1], ne[2], ne[3]);
		}
		return nullptr;
	}
	/* (compiler 4) more pointwise epilogues, as Inductor fuses a reduction's pointwise consumers: a plugin kernel's Float32 result that only the
	 * step reads, (1) times one Float32 value (the scale a product of the result had: the gradient of an attention written out, dS / sqrt(d)),
	 * applied as the kernel writes it (VisOp sm_os; of the result rounded to BFloat16 where the cast came first, as autocast writes a softmax
	 * gradient's), and (2) cast to BFloat16 (autocast's, for the products that read it): written in BFloat16 by the kernel. A pass over the result each, and its Float32 bytes. The kernels that take them: epi_scales(), epi_narrows() */
	static bool epi_scales(const VisOp &o) { return o.kind == VIS_SOFTMAX_GRAD && !o.sm_os; }
	static bool epi_narrows(const VisOp &o) { return (o.kind == VIS_SOFTMAX_GRAD || o.kind == VIS_GELU) && !(o.io16 & 4); }
	VisOp *own_kernel(ggml_tensor *m)
	{
		if (!own_op(m)) return nullptr;
		for (VisOp &x : pl->vis_ops) if ((const void *)&x == custom_params(m).userdata) return &x;
		return nullptr;
	}
	ggml_tensor *epilogue_scale(uint32_t i, const int64_t ne[4])
	{
		const sk_step &s = p->steps[i];
		if (!cuda || !pl->own_ops || (s.dtype != SK_FLOAT32 && s.dtype != SK_BFLOAT16) || s.noperands != 2) return nullptr;
		for (int side = 0; side < 2; side++) {
			const int32_t k = s.operands[side];
			ggml_tensor *m = v[k].t, *sc = v[s.operands[1 - side]].t;
			if (uses[k] != 1 || !m || !sc || m->type != gtype(s.dtype) || sc->type != GGML_TYPE_F32 || ggml_nelements(sc) != 1 || ggml_nelements(m) == 1) continue;
			VisOp *mo = own_kernel(m);
			if (!mo || !epi_scales(*mo) || m->ne[0] != ne[0] || m->ne[1] != ne[1] || m->ne[2] != ne[2] || m->ne[3] != ne[3]) continue;
			int js = GGML_MAX_SRC - 1;
			while (js >= 0 && !m->src[js]) js--;
			if (++js >= GGML_MAX_SRC) continue;
			m->src[js] = sc;
			mo->sm_os = js;
			mo->sm_os16 = m->type == GGML_TYPE_BF16;   /* (a scale of the BFloat16 result: of the value rounded, then rounded again, as the step's) */
			own_step((int32_t)i);
			if (!check) pl->epilogue_scales++;
			return m;
		}
		return nullptr;
	}
	ggml_tensor *epilogue_narrow(uint32_t i)
	{
		const sk_step &s = p->steps[i];
		if (!cuda || !pl->own_ops || s.dtype != SK_BFLOAT16 || s.noperands != 1) return nullptr;
		const int32_t k = s.operands[0];
		ggml_tensor *m = k >= 0 ? v[k].t : nullptr;
		if (!m || uses[k] != 1 || m->type != GGML_TYPE_F32 || !ggml_is_contiguous(m)) return nullptr;
		VisOp *mo = own_kernel(m);
		if (!mo || !epi_narrows(*mo)) return nullptr;
		/* (the kernel's node retyped before anything else reads it: its one reader is this cast) */
		m->type = GGML_TYPE_BF16;
		m->nb[0] = ggml_type_size(GGML_TYPE_BF16);
		for (int d = 1; d < GGML_MAX_DIMS; d++) m->nb[d] = m->nb[d - 1] * (size_t)m->ne[d - 1];
		mo->io16 |= 4;
		own_step((int32_t)i);
		if (!check) pl->epilogue_narrows++;
		return m;
	}
#endif
	/* (compiler 4, autocast) an operand of the BFloat16 attention kernels where another is BFloat16 (autocast's q, k, v): BFloat16, converted
	 * where it is Float32 (the kernels round it as they load it: the same numbers) */
	ggml_tensor *bf16_of(ggml_tensor *t)
	{
		if (t->type == GGML_TYPE_BF16) return t;
		if (ggml_tensor *o = own_convert(t, GGML_TYPE_BF16)) return o;   /* (a permuted view: its bytes converted in their order, the view again) */
		ggml_tensor *c = cont(t);
		if (ggml_tensor *o = own_convert(c, GGML_TYPE_BF16)) return o;
		return ggml_cast(g, c, GGML_TYPE_BF16);
	}
#ifdef SKEIN_GGML_CUDA_KERNELS
	/* (widen round 14) t, [B, heads, rows, D] in our order, as the permute (copied or not) of a Float32 [B, rows, heads, D]: that, contiguous (a
	 * model's split into heads). nullptr: not such a permute */
	/* (widen round 14) a permute's copy (permute() copies every permute that is not contiguous): the permuted view it copied, for a reader that takes
	 * strided operands (the product of views) */
	ggml_tensor *uncopied(ggml_tensor *t)
	{
		auto view_op = [](const ggml_tensor *x) { return x && (x->op == GGML_OP_PERMUTE || x->op == GGML_OP_TRANSPOSE); };
		if (t && t->op == GGML_OP_CONT && view_op(t->src[0])) t = t->src[0];
		/* (compiler 4) a permute of such a copy (a backward's transpose back of a forward's permute, the copy made for it): the permute of the
		 * view it copied, composed. The copy is left to its other readers or to none (24 a step of the chess model's) */
		if (view_op(t) && t->src[0] && t->src[0]->op == GGML_OP_CONT && view_op(t->src[0]->src[0])) {
			ggml_tensor *in = t->src[0]->src[0];
			if (t->op == GGML_OP_TRANSPOSE) return ggml_transpose(g, in);
			const int32_t *ax = (const int32_t *)t->op_params;
			return ggml_permute(g, in, ax[0], ax[1], ax[2], ax[3]);
		}
		return t;
	}
	/* (compiler 4) t, or the view a copy of t copied: an operand of attention's kernels read where it lies, its head dimension contiguous (Float32,
	 * even strides: the kernels' two-value loads). lay: its strides in elements of a batch, a head and a row ([D, rows, heads, B] in ggml's order) */
	ggml_tensor *heads_split(ggml_tensor *t)
	{
		ggml_tensor *c = t && t->op == GGML_OP_CONT ? t->src[0] : t;
		if (!c || c->op != GGML_OP_PERMUTE || c->type != GGML_TYPE_F32) return nullptr;
		const int32_t *ax = (const int32_t *)c->op_params;
		if (ax[0] != 0 || ax[1] != 2 || ax[2] != 1 || ax[3] != 3) return nullptr;
		return cont(c->src[0]);
	}
	/* (widen round 14) ggml_mul_mat(wt, x) of computed Float32 values on ggml-cuda as vision.cu's product of views (VIS_MATMUL): wt [K, M] and x [K, ..]
	 * as they are, a transposed view included, where ggml's product needs K contiguous in both and the translation copied the transpose of one or
	 * both first (a training step's dW = dy^T x and dx = dy W: 905 copies, 19 ms of SmolLM2's 225 ms step at 4,096 tokens). At 'high' a TF32 product
	 * (ggml-cuda's own for Float32), Float32 where exact; at 'medium' (a training step's autocast) both operands rounded to BFloat16 in the graph,
	 * each in the order its bytes lie in (a transposed view: its bytes converted as they are, the view taken again), Float32 sums. nullptr: not
	 * such a product (a batch of matrices, small sizes, an operand that is not a strided matrix) */
	/* (widen round 14) the held tensors an optimizer step of this plan updates (adamw's first operand): a training step's weights. At 'medium' their
	 * products are autocast's, BFloat16 (a copy made once a step, shared by the forward's and the backward's products); a model's other weights
	 * (inference, frozen ones) keep their products */
	std::vector<int32_t> trained_steps;   /* the steps of the held tensors adamw updates */
	bool trained_made = false;
	std::map<std::tuple<const ggml_tensor *, size_t, int64_t, int64_t, size_t>, ggml_tensor *> bf16_copy;   /* (the producer, offset, ne0, ne1, nb1) -> its BFloat16 copy */
	std::set<const ggml_tensor *> counted16;   /* (compiler 4) the copies counted in lowering_conversions */
	std::map<std::pair<const ggml_tensor *, int>, ggml_tensor *> convert_made;   /* (own_convert(): a value and the type) -> its conversion */
	const ggml_tensor *trained_root(const ggml_tensor *t)
	{
		if (!trained_made) {
			trained_made = true;
			for (uint32_t k = 0; k < p->nsteps; k++) {
				const sk_step &st_ = p->steps[k];
				if (st_.kind != SK_STEP_OP || st_.op != SKOP_ADAMW || !st_.noperands) continue;
				int32_t q = st_.operands[0];
				while (q >= 0 && p->steps[q].kind == SK_STEP_OP && (p->steps[q].op == SKOP_RESHAPE || p->steps[q].op == SKOP_CONTIGUOUS)) q = p->steps[q].operands[0];
				if (q >= 0) trained_steps.push_back(q);
			}
		}
		const ggml_tensor *r = t;
		while (r->view_src) r = r->view_src;
		if (r->type != GGML_TYPE_F32 || !ggml_is_contiguous(r)) return nullptr;
		for (int32_t q : trained_steps) {   /* (the steps' tensors read when asked: an input's tensor may be made after the first product) */
			const ggml_tensor *u = v[q].t;
			while (u && u->view_src) u = u->view_src;
			if (u == r) return r;
		}
		return nullptr;
	}
	/* (compiler 4) t a Float32 value that is a widening of BFloat16 values (own_convert()'s VIS_TO_F32 or ggml's cast), seen through the views and
	 * copies the translation made of it (a transpose, a permute, a copy of one, a reshape): the same view of the BFloat16 values, whatever its
	 * strides. nullptr: not such */
	ggml_tensor *b16_of(ggml_tensor *t, int depth = 0)
	{
		if (!t || depth > 16) return nullptr;
		if (t->type == GGML_TYPE_BF16) return t;
		if (t->type != GGML_TYPE_F32 || !t->src[0]) return nullptr;
		ggml_tensor *s = t->src[0];
		switch (t->op) {
		case GGML_OP_CUSTOM:
			if (!own_op(t) || s->type != GGML_TYPE_BF16 || !ggml_are_same_shape(s, t)) return nullptr;
			for (const VisOp &cv : pl->vis_ops) if ((const void *)&cv == custom_params(t).userdata) return cv.kind == VIS_TO_F32 ? s : nullptr;
			return nullptr;
		case GGML_OP_CPY:   /* (a widening cast, or a copy of a view: the same values) */
		case GGML_OP_CONT:
			return ggml_are_same_shape(s, t) ? b16_of(s, depth + 1) : nullptr;
		case GGML_OP_TRANSPOSE:
			if (ggml_tensor *b = b16_of(s, depth + 1)) return ggml_transpose(g, b);
			return nullptr;
		case GGML_OP_PERMUTE:
			if (ggml_tensor *b = b16_of(s, depth + 1)) { const int32_t *ax = (const int32_t *)t->op_params; return ggml_permute(g, b, ax[0], ax[1], ax[2], ax[3]); }
			return nullptr;
		case GGML_OP_RESHAPE:
			if (ggml_tensor *b = b16_of(s, depth + 1)) {
				if (ggml_are_same_shape(b, t)) return b;
				if (ggml_is_contiguous(b)) return ggml_reshape_4d(g, b, t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
			}
			return nullptr;
		case GGML_OP_VIEW:   /* (a view of a whole dense value: its strides and offset in BFloat16's elements) */
			if (t->view_src != s || !ggml_is_contiguous(s) || t->view_offs % 4 || t->nb[0] != 4) return nullptr;
			if (ggml_tensor *b = b16_of(s, depth + 1)) {
				if (ggml_are_same_shape(b, t) && t->view_offs == 0 && ggml_is_contiguous(t)) return b;
				if (ggml_is_contiguous(b)) return ggml_view_4d(g, b, t->ne[0], t->ne[1], t->ne[2], t->ne[3], t->nb[1] / 2, t->nb[2] / 2, t->nb[3] / 2, t->view_offs / 2);
			}
			return nullptr;
		default:
			return nullptr;
		}
	}
	/* bf16: both operands BFloat16 (a BFloat16 training step's: its activations, weights cast from their masters and gradients are BFloat16 in the
	 * graph): the product as they are, Float32 sums, the result BFloat16 (rounded once, as the cast of a Float32 result was), where the translation
	 * widened both operands to Float32 for ggml's product (copies of both, one rounded back inside it, and the result cast: 5 passes over the
	 * operands' size a product). Precision 'medium' and below, as autocast's; SKEIN_GGML_NO_BF16_MATMUL=1: as before */
	ggml_tensor *own_matmul(ggml_tensor *wt, ggml_tensor *x, int prec, bool exact, bool bf16 = false, bool out32 = false)
	{
		/* held16: x an activation of a Float32 step held in BFloat16 (a generated kernel's result that only products read: autocast's, the
		 * rounding they would do), times a Float32 operand; at 'medium' only */
		const bool held16 = !bf16 && x->type == GGML_TYPE_BF16 && wt->type == GGML_TYPE_F32;
		if (bf16 ? (prec > SK_PRECISION_MEDIUM || wt->type != GGML_TYPE_BF16 || x->type != GGML_TYPE_BF16 || getenv("SKEIN_GGML_NO_BF16_MATMUL"))
		         : ((wt->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32) && !held16)) return nullptr;
		if (!cuda || exact || prec > SK_PRECISION_HIGH) return nullptr;
		/* (a model's own weight: its products as before at 'medium', TF32 (bf16_product's rule: inference keeps its weights' products), only the
		 * copy of its transpose gone; a weight this plan's optimizer updates: autocast's, as an activation) */
		bool weight = false, trained_w = false;
		for (ggml_tensor *t : { wt, x }) {
			const bool held = param_of.count(t) || (t->view_src && param_of.count(t->view_src));
			if (bf16) {   /* (compiler 4, (iv)) the BFloat16 copy of a trained weight is libskein's cast now (compute dtypes), not to16's: the copy
			               * the product reads, of the weight's Float32 bytes (a view of the conversion, or ggml's copy to BFloat16) */
				const ggml_tensor *c = t;
				while (c->view_src) c = c->view_src;
				const bool conv = c->src[0] && c->src[0]->type == GGML_TYPE_F32 && (c->op == GGML_OP_CPY
					|| (c->op == GGML_OP_CUSTOM && own_op(c) && [&] { for (const VisOp &cv : pl->vis_ops) if ((const void *)&cv == custom_params(c).userdata) return cv.kind == VIS_TO_BF16; return false; }()));
				if (prec <= SK_PRECISION_MEDIUM && conv && trained_root(c->src[0])) trained_w = true;
				continue;
			}
			if (prec <= SK_PRECISION_MEDIUM && trained_root(t)) trained_w = true;
			else weight |= held;
		}
		if (x->ne[0] != wt->ne[0]) return nullptr;
		/* (compiler 4) a Float32 product at 'medium' of operands that are widenings of BFloat16 values (a Float32 step reading autocast's BFloat16
		 * activations): the BFloat16 values as they lie. The translation's widening was rounded back to BFloat16 for the product (by the
		 * conversion below, or ggml's of its second operand): the same values, two passes over each operand fewer; the Float32 sums */
		if (!bf16 && !held16 && prec <= SK_PRECISION_MEDIUM && !weight) {
			ggml_tensor *w16 = b16_of(wt), *x16 = b16_of(x);
			if (w16 || x16) {   /* (the other operand rounded to BFloat16 once, as the product would: a gradient's dy) */
				if (!w16) w16 = own_convert(wt, GGML_TYPE_BF16);
				if (!x16) x16 = own_convert(x, GGML_TYPE_BF16);
				if (w16 && x16)
					if (ggml_tensor *r = own_matmul(w16, x16, prec, exact, true, true)) return r;
			}
		}
		/* (compiler 4) a batch of products of BFloat16 operands (autocast's batched products: an attention written out, a head a matrix):
		 * cuBLAS's strided batch, each operand as it lies (its batch dimensions one stride apart, or a for every b). ggml's product took b
		 * in Float32 only: the translation widened it and ggml rounded it back, two passes over b a product and its Float32 copy held for
		 * the backward's (the chess model's looks layer: 3.6 GB at 12 heads) */
		int64_t batch = 1, sa = 0, sb = 0;
		if (wt->ne[2] != 1 || wt->ne[3] != 1 || (bf16 && !ggml_is_contiguous(x) && (x->ne[2] != 1 || x->ne[3] != 1))) {
			if (!bf16) return nullptr;
			auto stride = [](const ggml_tensor *t, int64_t *s) {   /* (dimensions 2 and 3 as one, of one stride: elements) */
				const size_t e = ggml_type_size(t->type);
				if (t->ne[2] > 1 && t->ne[3] > 1 && t->nb[3] != t->nb[2] * (size_t)t->ne[2]) return false;
				const size_t nb = t->ne[2] > 1 ? t->nb[2] : t->nb[3];
				if (nb % e) return false;
				*s = (int64_t)(nb / e);
				return true;
			};
			batch = x->ne[2] * x->ne[3];
			if (!stride(x, &sb)) return nullptr;
			if (wt->ne[2] * wt->ne[3] == 1) sa = 0;
			else if (wt->ne[2] != x->ne[2] || wt->ne[3] != x->ne[3] || !stride(wt, &sa)) return nullptr;
		}
		const int64_t K = wt->ne[0], M = wt->ne[1];
		if (batch == 1) {
			if (ggml_is_contiguous(x)) x = ggml_reshape_2d(g, x, K, ggml_nelements(x) / K);
			else if (x->ne[2] != 1 || x->ne[3] != 1) return nullptr;
		}
		const int64_t N = x->ne[1];
		if (M < 64 || N < 64 || K < 64 || M > INT32_MAX || N > INT32_MAX || K > INT32_MAX) return nullptr;
		/* an operand's layout: 1, its K axis of unit stride (rows of K); 2, its other axis (a transposed view); 0 neither. dense: no gaps */
		auto lay = [](const ggml_tensor *t, int64_t *ld, bool *dense) {
			const size_t e = ggml_type_size(t->type);
			if (t->nb[0] == e && t->nb[1] % e == 0 && t->nb[1] >= e * (size_t)t->ne[0]) { *ld = (int64_t)(t->nb[1] / e); *dense = *ld == t->ne[0]; return 1; }
			if (t->nb[1] == e && t->nb[0] % e == 0 && t->nb[0] >= e * (size_t)t->ne[1]) { *ld = (int64_t)(t->nb[0] / e); *dense = *ld == t->ne[1]; return 2; }
			return 0;
		};
		int64_t lda, ldb;
		bool da, db;
		const int la = lay(wt, &lda, &da), lb = lay(x, &ldb, &db);
		if (!la || !lb || lda > INT32_MAX || ldb > INT32_MAX) return nullptr;
		const bool half = bf16 || (prec <= SK_PRECISION_MEDIUM && !weight);
		if (held16 && !half) return nullptr;
		if (half && (!da || !db) && !(bf16 && batch > 1)) return nullptr;   /* (a batch of BFloat16 operands: rows of any stride, as cuBLAS takes them) */
		if (half && !bf16) {
			/* (the bytes in their own order converted, then the operand's view of them again: a contiguous conversion, not a transposing copy) */
			product_note();   /* (compiler 4: see-mode, the step's operands declared BFloat16, libskein's casts) */
			auto to16 = [&](ggml_tensor *t, int l) {
				if (t->type == GGML_TYPE_BF16) return t;   /* (held16: as it is) */
				ggml_tensor *k = l == 1 ? t : ggml_transpose(g, t);   /* (K contiguous: its rows) */
				/* (a value read by two products, a weight by the forward's and dx's, an activation by the forward's and dW's, dy by dx's and dW's:
				 * converted once, its copy kept for both, as autocast's cast cache; keyed by the node that made the bytes (not the root of the
				 * views: an in-place operation's result is another value in the same memory), the offset and the shape) */
				const ggml_tensor *n = k;
				while (n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_PERMUTE) n = n->src[0];
				ggml_tensor *&c = bf16_copy[{ n, k->view_src ? k->view_offs : 0, k->ne[0], k->ne[1], k->nb[1] }];
				if (!c && ggml_is_contiguous(k) && k->type == GGML_TYPE_F32 && ggml_nelements(k) / 4 < (int64_t)UINT32_MAX * 256) {   /* (compiler 4) the plugin's conversion, vectorised */
					VisOp cv;
					cv.kind = VIS_TO_BF16; cv.N = ggml_nelements(k);
					pl->vis_ops.push_back(cv);
					ggml_tensor *a1[1] = { k };
					c = ggml_custom_4d(g, GGML_TYPE_BF16, k->ne[0], k->ne[1], k->ne[2], k->ne[3], a1, 1, own_op_cpu, 1, &pl->vis_ops.back());
				}
				if (!c) { c = ggml_cast(g, k, GGML_TYPE_BF16); typed_note(check, pl); }
				else if (c->op == GGML_OP_CUSTOM && !counted16.count(c)) { counted16.insert(c); typed_note(check, pl); }
				return l == 1 ? c : ggml_transpose(g, c);
			};
			wt = to16(wt, la); x = to16(x, lb);
		}
		VisOp op;
		op.kind = VIS_MATMUL; op.O = M; op.N = N; op.C = K; op.half = half; op.exact = false;
		op.out16 = bf16 && !out32;   /* (out32: BFloat16 operands, the Float32 sums written as they are: a widening cast fused into the product) */
		op.mm_ta = la == 1; op.mm_tb = lb == 2; op.mm_lda = lda; op.mm_ldb = ldb;
		op.mm_batch = batch; op.mm_sa = sa; op.mm_sb = sb;
		if (!check) { pl->matmul_views++; if (half && trained_w) pl->matmul_bf16_weights++; }
		pl->vis_ops.push_back(op);
		pl->own_ops = true;
		ggml_tensor *args[2] = { wt, x };
		return ggml_custom_4d(g, bf16 && !out32 ? GGML_TYPE_BF16 : GGML_TYPE_F32, M, N, batch > 1 ? x->ne[2] : 1, batch > 1 ? x->ne[3] : 1, args, 2, own_op_cpu, 1, &pl->vis_ops.back());
	}
#endif
	/* (widen round 6) a view of contiguous bytes whose axes, adjacent ones in memory merged, are [b][a] or [b][a][c] of the bytes' [a][b][c]: made
	 * contiguous as the transpose of a 3-dimensional view of the bytes, which ggml-cuda copies with its tiled transpose kernel. Its condition
	 * (a source of ne[3] 1, the matrices packed) left the transposes of 4-dimensional values, [S, T, H, B] probabilities and the permutes of
	 * images, to the element-by-element copy: 48 ms of SmolLM2's step at 4,096 tokens, most of ResNet-50's 241 ms of copies */
	ggml_tensor *cont_transposed(ggml_tensor *t)
	{
		/* the node whose bytes t views, through t's own views, reshapes, permutes and transposes: not t->view_src, the tensor at the root, which
		 * the result of a copy into a tensor (ggml_cast's) or of an in-place operation is a view of too: a view of the root skipped that operation
		 * in the graph's order, and read the tensor before it was written (zeros from the ONNX convolutions, wrong gradients of take: caught by
		 * tests/ggml/r38_regressions.phpt's gradient of take along the last axis, onnx_ops.phpt and grad.phpt) */
		ggml_tensor *x = t;
		while (x->op == GGML_OP_VIEW || x->op == GGML_OP_RESHAPE || x->op == GGML_OP_PERMUTE || x->op == GGML_OP_TRANSPOSE) x = x->src[0];
		const size_t es = ggml_type_size(t->type);
		if (x == t || !t->view_src || t->view_offs != x->view_offs || x->type != t->type || !ggml_is_contiguous(x) || ggml_nelements(x) != ggml_nelements(t) || ggml_blck_size(t->type) != 1
			|| !(t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_I32)) return nullptr;
		int ax[4], n = 0;   /* t's axes of more than one element, in t's order */
		for (int i = 0; i < 4; i++) if (t->ne[i] > 1) ax[n++] = i;
		/* their order in memory: dense (each stride the product of the sizes below it) */
		int mem[4];
		for (int k = 0; k < n; k++) mem[k] = ax[k];
		std::sort(mem, mem + n, [&](int a, int b) { return t->nb[a] < t->nb[b]; });
		size_t want = es;
		for (int k = 0; k < n; k++) { if ((size_t)t->nb[mem[k]] != want) return nullptr; want *= (size_t)t->ne[mem[k]]; }
		int pos[4];   /* per t axis (of ax): its place in memory */
		for (int k = 0; k < n; k++) for (int q = 0; q < n; q++) if (mem[q] == ax[k]) pos[k] = q;
		/* groups of t's axes adjacent in memory too: [first place in memory, size] in t's order */
		int64_t gsz[4]; int gpos[4], ng = 0;
		for (int k = 0; k < n; k++) {
			if (ng && pos[k] == pos[k - 1] + 1) { gsz[ng - 1] *= t->ne[ax[k]]; continue; }
			gpos[ng] = pos[k]; gsz[ng++] = t->ne[ax[k]];
		}
		int64_t A, B, C = 1;   /* the bytes as [A][B][C] (A innermost); t is [B][A][C] */
		if (ng == 2 && gpos[0] > gpos[1]) { B = gsz[0]; A = gsz[1]; }
		else if (ng == 3 && gpos[1] == 0 && gpos[0] < gpos[2]) { B = gsz[0]; A = gsz[1]; C = gsz[2]; }
		else return nullptr;
		ggml_tensor *v = ggml_view_3d(g, x, A, B, C, (size_t)A * es, (size_t)A * B * es, 0);
		ggml_tensor *r = ggml_cont(g, ggml_transpose(g, v));
		return ggml_reshape_4d(g, r, t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
	}
	/* (widen round 5) a flash attention mask that every sequence shares (ne[3] 1, q's ne[3] more) as a view whose stride along the sequences is 0:
	 * ggml-cuda's scan of the mask (flash_attn_mask_to_KV_max in launch_fattn) steps by the mask's nb[3] per sequence whatever its ne[3], so the
	 * second and later sequences read past the mask's end: SmolLM2-135M's checkpointed step at B = 2, T = 1024 faulted ("illegal memory access"),
	 * and elsewhere it read whatever lay there, from which it skips key tiles */
	ggml_tensor *fa_mask(ggml_tensor *m, const ggml_tensor *q)
	{
		if (!m || !cuda || m->ne[3] != 1 || q->ne[3] <= 1 || m->nb[3] == 0) return m;   /* (nb[3] 0: made so already, a LenView cut) */
		return ggml_view_4d(g, m, m->ne[0], m->ne[1], m->ne[2], 1, m->nb[1], m->ne[2] == 1 ? 0 : m->nb[2], 0, 0);
	}
	/* (issue #21) the rows a flash attention mask of T rows a sequence needs in memory past its last sequence's start: ggml-cuda's scan of the mask
	 * (flash_attn_mask_to_KV_max, launch_fattn: several sequences, 1024 queries or more) reads a query tile's ncols1 rows, up to 64, whatever
	 * the mask's rows, and so up to 63 rows past the end of a mask of fewer: past the plan's input memory it faulted ("an illegal memory access",
	 * reported at the next launch: SkeinApp's soak, decode steps of 2 to 4 sequences of Qwen3-0.6B coalesced, within minutes). What lies in
	 * the rows past a sequence's only widens the keys the scan keeps, and the kernels' results there are dropped */
	int64_t fa_room(int64_t T) const { return cuda ? GGML_PAD(T, 64) - T : 0; }
	/* a mask leaf of `rows` rows of S keys (Float16) with that room after them, and its view as flash attention reads it: [S, T, 1, B] */
	ggml_tensor *fa_leaf(int64_t S, int64_t rows, int64_t T)
	{
		ggml_tensor *t = ggml_new_tensor_2d(in, GGML_TYPE_F16, S, rows + fa_room(T));
		ggml_set_input(t);
		return t;
	}
	ggml_tensor *fa_rows(ggml_tensor *leaf, int64_t T, int64_t B)
	{
		if (B == 1 && leaf->ne[1] == T) return leaf;
		return ggml_view_4d(g, leaf, leaf->ne[0], T, 1, B, leaf->nb[1], leaf->nb[1] * T, leaf->nb[1] * T, 0);
	}
	/* wt @ xa at Float32 precision; on ggml-cuda, more than 16 rows of a Float16 or BFloat16 weight [K, N] in parts of 16 rows (*in_parts set).
	 * ggml-cuda gives such a product to cuBLAS, which at Float32 precision first converts the whole weight to Float32 (its bytes read, 4
	 * written and read again) at every run; each part of 16 rows, its own kernels' limit (mmf.cu), reads the weight as it is: while the parts
	 * read fewer bytes than the conversion moves (parts * size < size + 8). The parts' numerics are those of 16 rows and fewer. Round 84: a
	 * batched decode step of Qwen3.5-0.8B at 32 sequences spent 7 of its 27 ms converting */
	ggml_tensor *mul_mat_f32(ggml_tensor *wt, ggml_tensor *xa, bool *in_parts = nullptr, int prec = SK_PRECISION_HIGHEST)
	{
		const bool f16_ok = prec <= SK_PRECISION_HIGH;
		/* (round 101) a BFloat16 weight's activation staged in BFloat16 (Float32 sums) is within 'medium' (the activation's rounding, 2^-9): the
		 * default under prefer speed. ggml-cuda gave such a product at Float32 precision to cuBLAS, which converted the whole weight to Float32 at
		 * every run and multiplied without tensor cores: 92% of a 4,096-token prefill of a BF16 8B model (general-3090.md) */
		const bool bf16_ok = prec <= SK_PRECISION_MEDIUM;
		const int64_t parts = (xa->ne[1] + 15) / 16, ts = (int64_t)ggml_type_size(wt->type);
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (cuda && f16_ok && pl->f16_gemm_rows > 0 && wt->type == GGML_TYPE_F16 && wt->ne[2] == 1 && wt->ne[3] == 1 && xa->type == GGML_TYPE_F32
			&& xa->ne[2] == 1 && xa->ne[3] == 1 && xa->ne[1] >= pl->f16_gemm_rows && ggml_is_contiguous(xa) && ggml_is_contiguous(wt)) {
			ggml_tensor *args[2] = { xa, wt };
			pl->own_ops = true;
			if (in_parts) *in_parts = true;
			return ggml_custom_4d(g, GGML_TYPE_F32, wt->ne[1], xa->ne[1], 1, 1, args, 2, own_op_cpu, 1, &gemm_f16_own);
		}
		/* a Float16 weight times many rows (a transformer's products over an image's tokens, a prompt's): the plugin's staged product
		 * (vision.cu: cuBLAS with 16-bit operands and a Float32 result). From LINEAR_ROWS rows on: below, the batched decode's kernels and
		 * ggml's own are measured and chosen (pass_rows, f16_gemm_rows, q4k_mma_rows) */
		if (cuda && pl->vis_linear && ((f16_ok && wt->type == GGML_TYPE_F16) || (bf16_ok && wt->type == GGML_TYPE_BF16)) && wt->ne[2] == 1 && wt->ne[3] == 1 && xa->type == GGML_TYPE_F32 && xa->ne[2] == 1
			&& xa->ne[3] == 1 && xa->ne[1] >= (bf16_ok && wt->type == GGML_TYPE_BF16 ? 17 : LINEAR_ROWS) && wt->ne[0] <= INT32_MAX && wt->ne[1] <= INT32_MAX && ggml_is_contiguous(xa) && ggml_is_contiguous(wt)) {
			VisOp op;
			op.kind = VIS_LINEAR; op.N = xa->ne[1]; op.C = xa->ne[0]; op.O = wt->ne[1]; op.wtype = wt->type == GGML_TYPE_BF16 ? VIS_W_BF16 : VIS_W_F16;
			op.sums16 = pl->f16_sums && op.C <= F16_SUMS_K && op.wtype == VIS_W_F16;
			pl->vis_ops.push_back(op);
			pl->own_ops = true;
			if (in_parts) *in_parts = true;
			ggml_tensor *args[2] = { xa, wt };
			return ggml_custom_4d(g, GGML_TYPE_F32, wt->ne[1], xa->ne[1], 1, 1, args, 2, own_op_cpu, 1, &pl->vis_ops.back());
		}
#endif
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* (ternary round 7) a Float16, BFloat16 or Float32 weight of few rows times 2 to 16 rows: the plugin's kernel (mv_f16.cuh: exact products,
		 * Float32 sums), whose blocks split K as well, where ggml-cuda's tile kernel would run on fewer blocks than the device has SMs
		 * (skein_mv16_takes()). Qwen3.5's joined in_proj_a/b (Float32, 96 rows) at 8 rows: 28 us, 48 a step */
		if (cuda && pl->mv16 && (wt->type == GGML_TYPE_F16 || wt->type == GGML_TYPE_BF16 || wt->type == GGML_TYPE_F32) && wt->ne[2] == 1 && wt->ne[3] == 1 && xa->type == GGML_TYPE_F32
			&& xa->ne[2] == 1 && xa->ne[3] == 1 && xa->ne[1] >= 2 && xa->ne[1] <= 16 && wt->ne[0] % 8 == 0 && wt->ne[0] <= INT32_MAX && wt->ne[1] <= INT32_MAX
			&& ggml_is_contiguous(xa) && ggml_is_contiguous(wt) && xa->view_offs % 16 == 0 && wt->view_offs % 16 == 0
			&& pl->be && skein_mv16_takes(pl->be, wt->ne[0], wt->ne[1], xa->ne[1])) {
			ggml_tensor *args[2] = { xa, wt };
			pl->own_ops = true;
			return ggml_custom_4d(g, GGML_TYPE_F32, wt->ne[1], xa->ne[1], 1, 1, args, 2, own_op_cpu, 1, &mv16_own);
		}
#endif
		if (cuda && (wt->type == GGML_TYPE_F16 || wt->type == GGML_TYPE_BF16) && wt->ne[2] == 1 && wt->ne[3] == 1 && xa->type == GGML_TYPE_F32
			&& !(f16_ok && pl->f16_gemm_rows > 0 && wt->type == GGML_TYPE_F16) && !(pl->vis_linear && bf16_ok && wt->type == GGML_TYPE_BF16)) pl->pass_rows = 16;   /* (round 87:
			* more rows go in parts of 16: a batched pass of 16 rows is as cheap per row, g_plan_info's pass_rows) */
		if (cuda && (wt->type == GGML_TYPE_F16 || wt->type == GGML_TYPE_BF16) && wt->ne[2] == 1 && wt->ne[3] == 1 && xa->type == GGML_TYPE_F32
			&& xa->ne[2] == 1 && xa->ne[3] == 1 && parts > 1 && parts * ts < ts + 8 && ggml_is_contiguous(xa)) {
			std::vector<ggml_tensor *> ps;
			for (int64_t c0 = 0; c0 < xa->ne[1]; c0 += 16) {
				/* (each part as a product of its rows alone: the plugin's own kernel where it takes them, ternary round 7) */
				ggml_tensor *pr = mul_mat_f32(wt, ggml_view_2d(g, xa, xa->ne[0], std::min<int64_t>(16, xa->ne[1] - c0), xa->nb[1], (size_t)c0 * xa->nb[1]), nullptr, prec);
				ps.push_back(pr);
			}
			while (ps.size() > 1) {
				std::vector<ggml_tensor *> next;
				for (size_t q = 0; q < ps.size(); q += 2) next.push_back(q + 1 < ps.size() ? ggml_concat(g, ps[q], ps[q + 1], 1) : ps[q]);
				ps.swap(next);
			}
			if (in_parts) *in_parts = true;
			return ps[0];
		}
		ggml_tensor *r = ggml_mul_mat(g, wt, xa);
		ggml_mul_mat_set_prec(r, GGML_PREC_F32);
		return r;
	}
	/* 1 where x (Float32) is NaN, else 0: 1 - step(|x| + 1) (|NaN| + 1 is NaN, and step(NaN) is 0) */
	ggml_tensor *nan01(ggml_tensor *x) { return ggml_scale_bias(g, ggml_step(g, ggml_scale_bias(g, ggml_abs(g, x), 1.0f, 1.0f)), -1.0f, 1.0f); }
	/* x == 0 as Float32 1 and 0 (NaN: 0): 1 - step(|x|) where x is ordered (|x| + 1 > 0: not NaN) */
	ggml_tensor *eq0(ggml_tensor *x)
	{
		ggml_tensor *ax = ggml_abs(g, x);
		return ggml_mul(g, ggml_scale_bias(g, ggml_step(g, ax), -1.0f, 1.0f), ggml_step(g, ggml_scale_bias(g, ax, 1.0f, 1.0f)));
	}
	/* x as the matrix [rest, M] of its ggml dimension k (M elements) against all the others: what get_rows, get_rows_back and set_rows index (a copy,
	 * contiguous); outer_back() turns such a matrix (of another M) back. 4-D shapes nek: x's with k outermost */
	ggml_tensor *outer(ggml_tensor *x, int k, int64_t nek[4])
	{
		int pa[4];
		for (int j = 0; j < 4; j++) pa[j] = j < k ? j : j == k ? 3 : j - 1;
		/* (compiler 4) k outermost already but for dimensions of one element (an embedding table's rows: [D, V, 1, 1]): the same order of the
		 * elements, a reshape (the copy was a pass over the table, 1.5 ms of Qwen3-0.6B's step each way) */
		bool moved = false;
		for (int j = k + 1; j < 4; j++) moved = moved || x->ne[j] != 1;
		ggml_tensor *y;
		if (!moved && ggml_is_contiguous(x)) { int64_t ne[4]; for (int j = 0; j < 4; j++) ne[pa[j]] = x->ne[j]; y = ggml_reshape_4d(g, x, ne[0], ne[1], ne[2], ne[3]); }
		else y = copy(ggml_permute(g, x, pa[0], pa[1], pa[2], pa[3]));
		for (int j = 0; j < 4; j++) nek[j] = y->ne[j];
		return ggml_reshape_2d(g, y, nek[0] * nek[1] * nek[2], nek[3]);
	}
	ggml_tensor *outer_back(ggml_tensor *m, int k, const int64_t nek[4])
	{
		ggml_tensor *y = ggml_reshape_4d(g, cont(m), nek[0], nek[1], nek[2], m->ne[1]);
		int pa[4];
		for (int j = 0; j < 4; j++) pa[j] = j < k ? j : j == 3 ? k : j + 1;
		bool moved = false;   /* (compiler 4: as outer()'s, the dimensions after k of one element: a reshape) */
		for (int j = k; j < 3; j++) moved = moved || y->ne[j] != 1;
		if (!moved) { int64_t ne[4]; for (int j = 0; j < 4; j++) ne[pa[j]] = y->ne[j]; return ggml_reshape_4d(g, y, ne[0], ne[1], ne[2], ne[3]); }
		return copy(ggml_permute(g, y, pa[0], pa[1], pa[2], pa[3]));
	}
	/* t, or a contiguous copy where its elements are not adjacent (ggml-cpu's REPEAT asserts adjacent source elements) */
	ggml_tensor *unit_stride(ggml_tensor *t) { return t->nb[0] != ggml_type_size(t->type) ? ggml_cont(g, t) : t; }
	ggml_tensor *rep(ggml_tensor *t, ggml_tensor *like) { return ggml_repeat(g, unit_stride(t), like); }
	/* t (broadcastable) as a contiguous Float32 tensor of the shape ne */
	ggml_tensor *full_f32(ggml_tensor *t, const int64_t ne[4])
	{
		t = f32(t);
		if (!(t->ne[0] == ne[0] && t->ne[1] == ne[1] && t->ne[2] == ne[2] && t->ne[3] == ne[3])) t = rep(t, shape_tmpl(ne));
		return cont(t);
	}
	/* c ? a : b, elementwise, exact for every value (infinities and NaN too, which a product with c is not): the pair (a, b) of each element as two
	 * rows, of which get_rows picks row 1 - c. A c that is the same along the inner dimensions (a choice per row: a slot's states reset at position 0)
	 * picks whole rows of those dimensions (get_rows of one-element rows is slow: 190 us for a million elements on ggml-cuda) */
	ggml_tensor *select(ggml_tensor *c, ggml_tensor *a, ggml_tensor *b, const int64_t ne[4])
	{
		int64_t n = ne[0] * ne[1] * ne[2] * ne[3], len = 1;
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (cuda && !check && n >= 65536) {   /* (round 96) one kernel: an operand of n values (broadcast ones made so) or of one */
			auto op = [&](ggml_tensor *x) {
				/* (widen round 11) a constant of the full shape (where(c, 0.0, g): ReLU's gradient) read as its one value: ResNet-50's step made
				 * 115 of them, an arange and a scale over up to 26M values each */
				auto k = large_consts.find(x);
				if (k != large_consts.end()) { const int64_t one[4] = { 1, 1, 1, 1 }; x = filled(one, k->second); }
				ggml_tensor *f = ggml_nelements(x) == 1 ? f32(x) : full_f32(x, ne);
				return ggml_reshape_1d(g, cont(f), ggml_nelements(f));
			};
			/* (widen round 14) c the step of a difference x - y (max(x, 0) and the masks of its gradient, made of ReLU: a full tensor of the scalar, the
			 * difference, its step and the select, four passes over the values of each of ResNet-50's 98 ReLUs and their gradients): one kernel
			 * that compares as step() does. SKEIN_GGML_NO_SELECT_GT=1: the step as a value */
			ggml_tensor *d = c->op == GGML_OP_UNARY && ggml_get_unary_op(c) == GGML_UNARY_OP_STEP && c->type == GGML_TYPE_F32 ? c->src[0] : nullptr;
			if (d && d->op == GGML_OP_SUB && d->src[0]->type == GGML_TYPE_F32 && d->src[1]->type == GGML_TYPE_F32 && ggml_nelements(d) == n && !getenv("SKEIN_GGML_NO_SELECT_GT")) {
				auto one = [](ggml_tensor *x) { return x->op == GGML_OP_REPEAT && ggml_nelements(x->src[0]) == 1 ? x->src[0] : x; };   /* (a broadcast scalar as its one value) */
				ggml_tensor *args4[4] = { op(one(d->src[0])), op(one(d->src[1])), op(a), op(b) };
				ggml_tensor *f = ggml_custom_4d(g, GGML_TYPE_F32, n, 1, 1, 1, args4, 4, own_op_cpu, 1, &select_gt_own);
				pl->own_ops = true;
				return ggml_reshape_4d(g, f, ne[0], ne[1], ne[2], ne[3]);
			}
			ggml_tensor *args[3] = { op(c), op(a), op(b) };
			ggml_tensor *f = ggml_custom_4d(g, GGML_TYPE_F32, n, 1, 1, 1, args, 3, own_op_cpu, 1, &select_own);
			pl->own_ops = true;
			return ggml_reshape_4d(g, f, ne[0], ne[1], ne[2], ne[3]);
		}
#endif
		int j = 0;
		while (j < 4 && c->ne[j] == 1) len *= ne[j++];
		int64_t rows = n / len, cne[4] = { 1, 1, 1, 1 };
		for (int q = j; q < 4; q++) cne[q] = ne[q];
		ggml_tensor *pairs = ggml_concat(g, ggml_reshape_3d(g, full_f32(a, ne), len, 1, rows), ggml_reshape_3d(g, full_f32(b, ne), len, 1, rows), 1);   /* [len, 2, rows] */
		ggml_tensor *idx = ggml_cast(g, ggml_reshape_2d(g, ggml_scale_bias(g, full_f32(c, cne), -1.0f, 1.0f), 1, rows), GGML_TYPE_I32);   /* [1, rows] */
		return ggml_reshape_4d(g, get_rows(g, pairs, idx), ne[0], ne[1], ne[2], ne[3]);
	}
	/* A Float32 product at matmul precision 'highest' on a device whose batched Float32 products are 'high' (ggml-cuda, ggml-vulkan: they round
	 * their inputs to TF32, 11 significant bits, and add in Float32). Each operand is split into a high part of 11 bits and the rest (Veltkamp:
	 * c = 8193 x, hi = c - (c - x), lo = x - hi), and the product is hi hi + hi lo + lo hi: the high parts multiply exactly, the low parts lose
	 * 2^-11 of their 2^-11, and lo lo (2^-22) is left out, so the error is about Float32's own (CUTLASS's 3xTF32). Values above 2^100 are
	 * split scaled by 2^-40 (8193 x would overflow). Where an operand is not finite the split is NaN: those results are the plain product's,
	 * so infinities and NaN come out as Float32's products give them. */
	/* a product's operand at an offset GPU kernels can bind: ggml-vulkan asserts on a view whose offset is not a multiple of the device's storage
	 * buffer alignment (up to 256 bytes); such a view is copied (a view of a Float32 slice of a row: the gradient of inv()) */
	ggml_tensor *bindable(ggml_tensor *t)
	{
		return !cpu && t->view_src && t->view_offs % 256 ? ggml_cont(g, t) : t;
	}
	/* A Float32 product on a device whose batched kernels stage the inputs as Float16 (ggml-vulkan on an RTX 3090, ggml-metal) but whose
	 * matrix-vector kernels are Float32 up to chunk_rows rows: x's rows in parts of that many, each part's product, joined (pairwise). Exact, and
	 * slower the more rows: each part reads the weight */
	ggml_tensor *mul_mat_rows(ggml_tensor *w, ggml_tensor *x)
	{
		auto join = [&](std::vector<ggml_tensor *> parts, int dim) {   /* (pairwise: each value copied log2(parts) times) */
			while (parts.size() > 1) {
				std::vector<ggml_tensor *> next;
				for (size_t q = 0; q < parts.size(); q += 2) next.push_back(q + 1 < parts.size() ? ggml_concat(g, parts[q], parts[q + 1], dim) : parts[q]);
				parts.swap(next);
			}
			return parts[0];
		};
		auto at = [&](ggml_tensor *t, int64_t r0, int64_t n, int64_t i2, int64_t i3) {   /* rows r0 .. r0 + n of one matrix of the batch */
			return ggml_cont(g, ggml_view_2d(g, t, t->ne[0], n, t->nb[1], (size_t)r0 * t->nb[1] + (size_t)(t->ne[2] > 1 ? i2 : 0) * t->nb[2] + (size_t)(t->ne[3] > 1 ? i3 : 0) * t->nb[3]));
		};
		if (x->ne[1] <= chunk_rows && x->ne[2] == 1 && x->ne[3] == 1) {   /* (one part: the product as it is) */
			ggml_tensor *m = ggml_mul_mat(g, w, x);
			ggml_mul_mat_set_prec(m, GGML_PREC_F32);
			return m;
		}
		std::vector<ggml_tensor *> b3;
		for (int64_t i3 = 0; i3 < x->ne[3]; i3++) {
			std::vector<ggml_tensor *> b2;
			for (int64_t i2 = 0; i2 < x->ne[2]; i2++) {
				ggml_tensor *wm = at(w, 0, w->ne[1], i2, i3);
				std::vector<ggml_tensor *> rows;
				for (int64_t r0 = 0; r0 < x->ne[1]; r0 += chunk_rows) {
					ggml_tensor *m = ggml_mul_mat(g, wm, at(x, r0, std::min<int64_t>(chunk_rows, x->ne[1] - r0), i2, i3));
					ggml_mul_mat_set_prec(m, GGML_PREC_F32);
					rows.push_back(m);
				}
				b2.push_back(join(rows, 1));
			}
			b3.push_back(join(b2, 2));
		}
		return join(b3, 3);
	}
	/* (archs round 14) A product on a device whose batched kernels stage a Float32 activation as Float16 (ggml-vulkan, ggml-metal: product_class()
	 * below 'medium'), rows of more than chunk_rows: its rows scaled first so that their root mean square is 2^14 / sqrt(K), the result rows scaled
	 * back. The largest value of a row is at most sqrt(K) times its root mean square, so at most 2^14 in the staged operand: an activation above
	 * 65504 is no longer inf, and a row of values near 1e-6 no longer sits among Float16's subnormals. The scale is not a power of two (a power of two
	 * needs the row's largest value, which ggml has no reduction for), so it adds a rounding of 2^-24 relative, far below the Float16 staging's 2^-11.
	 * A stopgap until the compiler track's generated Vulkan kernels scale by powers of two in the kernel. A row with an inf or NaN gives NaN (it
	 * gave inf or NaN before); a row whose values are all below 2^-60 is not lifted */
	ggml_tensor *scaled_mm(ggml_tensor *w, ggml_tensor *x, const std::function<ggml_tensor *(ggml_tensor *, ggml_tensor *)> &mm)
	{
		if (cpu || cuda || prod_prec >= SK_PRECISION_MEDIUM || x->type != GGML_TYPE_F32 || x->ne[1] <= chunk_rows || x->ne[0] < 1 || ggml_is_quantized(w->type)) return mm(w, x);
		const float c = 0x1p14f / sqrtf((float)x->ne[0]);
		ggml_tensor *ms = ggml_scale_bias(g, ggml_sum_rows(g, ggml_sqr(g, x)), 1.0f / (float)x->ne[0], 0x1p-120f);   /* [1, rows, ..] */
		ggml_tensor *rt = ggml_sqrt(g, ms);
		ggml_tensor *s = ggml_div(g, ggml_scale_bias(g, rt, 0.0f, c), rt);   /* c / rt */
		ggml_tensor *y = mm(w, ggml_mul(g, x, s));
		return ggml_mul(g, y, ggml_scale(g, rt, 1.0f / c));
	}
	/* (archs round 14) The values of an attention whose kernels stage them as Float16 (the plugin's fused kernels, ggml's flash attention, Float16-staged
	 * products): scaled per sample so that their root mean square is 2^14 / sqrt(N) (no value above 2^14), *inv the factor that scales the result back
	 * (the output and, in the gradient, dq and dk are linear in v; dv is not). V above 65504 was inf, and values near 1e-6 were subnormals, losing
	 * their precision (a relative error of 0.26 of the largest output). Not a power of two, so a rounding of 2^-24 more. The scores need nothing: Float32
	 * sums of Float16 operands, each within range for a real model. null *inv: not scaled (matmul precision 'highest' runs Float32 products). */
	ggml_tensor *attention_v_scaled(ggml_tensor *vv, int prec, ggml_tensor **inv)
	{
		*inv = nullptr;
		if (cpu || prec >= SK_PRECISION_HIGHEST || (!cuda && prod_prec >= SK_PRECISION_MEDIUM) || ggml_nelements(vv) == 0) return vv;
		vv = f32(vv);
		const int64_t per = vv->ne[0] * vv->ne[1] * vv->ne[2];   /* the elements of a sample */
		/* (compiler 4) v as any view (a slice of a fused qkv product, split into heads): its squares by the broadcast product, which reads strides
		 * (ggml's square and its sum of rows want it contiguous); the scaled v is written contiguous, the one pass a copy would have made */
		ggml_tensor *sq = ggml_sum_rows(g, ggml_is_contiguous(vv) ? ggml_sqr(g, vv) : ggml_mul(g, vv, vv));   /* [1, S, Hk, B] */
		ggml_tensor *ms = ggml_scale_bias(g, ggml_sum_rows(g, ggml_reshape_4d(g, sq, vv->ne[1] * vv->ne[2], 1, 1, vv->ne[3])), 1.0f / (float)per, 0x1p-120f);   /* [1, 1, 1, B] */
		ggml_tensor *rt = ggml_sqrt(g, ms);
		const float c = 0x1p14f / sqrtf((float)per);
		ggml_tensor *sc = ggml_div(g, ggml_scale_bias(g, rt, 0.0f, c), rt);
		*inv = ggml_scale(g, rt, 1.0f / c);
		return ggml_mul(g, vv, sc);
	}
	ggml_tensor *mul_mat_exact(ggml_tensor *w, ggml_tensor *x)
	{
		w = bindable(w); x = bindable(x);
		if ((w->ne[2] != x->ne[2] || w->ne[3] != x->ne[3]) && !runs(ggml_mul_mat(g, w, x)))   /* (a device without this broadcast: the weight repeated) */
			w = rep(w, ggml_new_tensor_4d(g, GGML_TYPE_F32, w->ne[0], w->ne[1], x->ne[2], x->ne[3]));
		if (prod_prec < SK_PRECISION_HIGH) return mul_mat_rows(w, x);
		auto split = [&](ggml_tensor *t, ggml_tensor **lo) {
			t = cont(t);
			ggml_tensor *big = ggml_step(g, ggml_scale_bias(g, ggml_abs(g, t), 1.0f, -0x1p100f));   /* 1 above 2^100 (and for inf), 0 else */
			/* 2^-40 or 1, and its inverse, as sums of two exact terms (ternary round 4: it was big * (2^-40 - 1) + 1, whose factor is -1 in Float32,
			 * so the scale of a value above 2^100 was 0, its high part 0 / 0, and the product fell back to the plain one, 'high' not 'highest':
			 * exact_products.phpt on the RTX PRO 6000, where that product is TF32; and hi was divided by the scale, which -use_fast_math need not
			 * give exactly) */
			ggml_tensor *keep = ggml_scale_bias(g, big, -1.0f, 1.0f);   /* 1 - big: 0 or 1 */
			ggml_tensor *sc = ggml_add(g, keep, ggml_scale(g, big, 0x1p-40f)), *isc = ggml_add(g, keep, ggml_scale(g, big, 0x1p40f));
			ggml_tensor *z = ggml_mul(g, t, sc), *c = ggml_scale(g, z, 8193.0f);
			ggml_tensor *hi = ggml_mul(g, ggml_sub(g, c, ggml_sub(g, c, z)), isc);
			*lo = ggml_sub(g, t, hi);
			return hi;
		};
		ggml_tensor *wl, *xl, *wh = split(w, &wl), *xh = split(x, &xl);
		auto mm = [&](ggml_tensor *a, ggml_tensor *b) { ggml_tensor *m = ggml_mul_mat(g, a, b); ggml_mul_mat_set_prec(m, GGML_PREC_F32); return m; };
		ggml_tensor *r3 = ggml_add(g, mm(wh, xh), ggml_add(g, mm(wh, xl), mm(wl, xh)));
		ggml_tensor *fin = ggml_step(g, ggml_scale_bias(g, ggml_abs(g, ggml_sub(g, r3, r3)), 1.0f, 1.0f));   /* 1 where finite (NaN - NaN, inf - inf: NaN) */
		int64_t rne[4] = { r3->ne[0], r3->ne[1], r3->ne[2], r3->ne[3] };
		return select(fin, r3, mm(w, x), rne);
	}
	/* a constant of the shape ne: computed where it is needed (an arange scaled to 0, plus c). ggml_fill() of a shape's template made the template
	 * a leaf of the graph, and ggml's allocator lays leaves out before everything else: a training step's 900 of them, each freed after its fill,
	 * left more holes than the allocator keeps track of (it aborted the process) */
	/* erf of a contiguous Float32 x of shape ne: Abramowitz and Stegun 7.1.26, sign(x) (1 - poly(t) exp(-x^2)), t = 1 / (1 + 0.3275911 |x|),
	 * |error| <= 1.5e-7 (ggml has no erf) */
	ggml_tensor *erf_poly(ggml_tensor *x, const int64_t ne[4])
	{
		ggml_tensor *t = ggml_div(g, filled(ne, 1.0f), ggml_scale_bias(g, ggml_abs(g, x), 0.3275911f, 1.0f));
		const float c[5] = { 0.254829592f, -0.284496736f, 1.421413741f, -1.453152027f, 1.061405429f };
		ggml_tensor *poly = ggml_scale_bias(g, t, c[4], c[3]);
		for (int k = 2; k >= 0; k--) poly = ggml_add(g, ggml_mul(g, poly, t), filled(ne, c[k]));
		poly = ggml_mul(g, poly, t);
		ggml_tensor *e = ggml_mul(g, poly, ggml_exp(g, ggml_neg(g, ggml_mul(g, x, x))));
		return ggml_mul(g, ggml_sgn(g, x), ggml_scale_bias(g, e, -1.0f, 1.0f));
	}

	ggml_tensor *filled(const int64_t ne[4], float c)
	{
		int64_t n = ne[0] * ne[1] * ne[2] * ne[3];
		if (n == 0) {   /* (no elements: a view of none of one, as ggml_arange() makes nothing of no length) */
			ggml_tensor *one = ggml_scale_bias_inplace(g, ggml_arange(g, 0.0f, 1.0f, 1.0f), 0.0f, c);
			return ggml_view_4d(g, one, ne[0], ne[1], ne[2], ne[3], 4 * (size_t)ne[0], 4 * (size_t)(ne[0] * ne[1]), 4 * (size_t)(ne[0] * ne[1] * ne[2]), 0);
		}
		/* (widen round 11) a small constant is made once per graph and shared: ResNet-50's step made 462 of at most 256 values, each an arange and
		 * a scale (the program's full() constants, the optimizer's). Not the large ones: shared, they would stay alive between their uses */
		uint32_t cb;
		memcpy(&cb, &c, 4);
		if (n <= 4096) {
			ggml_tensor *&k = small_consts[{ n, cb }];
			if (!k) k = ggml_scale_bias_inplace(g, ggml_arange(g, 0.0f, (float)n, 1.0f), 0.0f, c);
			return ggml_reshape_4d(g, k, ne[0], ne[1], ne[2], ne[3]);
		}
		ggml_tensor *r = ggml_reshape_4d(g, ggml_scale_bias_inplace(g, ggml_arange(g, 0.0f, (float)n, 1.0f), 0.0f, c), ne[0], ne[1], ne[2], ne[3]);
		large_consts[r] = c;
		return r;
	}
	std::map<std::pair<int64_t, uint32_t>, ggml_tensor *> small_consts;
	std::map<const ggml_tensor *, float> large_consts;   /* (widen round 11) filled() results too large to share: their value, for select() to read as one */
	const bool no_weight_cast_once = getenv("SKEIN_GGML_NO_WEIGHT_CAST_ONCE") != nullptr;
	std::map<int64_t, ggml_tensor *> dim_consts;   /* (compiler round 7) the sizes the program asks for (SKOP_DIM), each a value of the plan */
	/* take()'s indices (step k, held as t) of an axis of dim rows, flattened, as get_rows reads them: a negative index counts from the end (the
	 * reference's take; get_rows would read out of bounds), except where they cannot be negative (topk's, an arange from 0 up) */
	/* the values step k can hold, when the program says (an integer interval): arange, topk's indices (of its axis), a constant, and what passes
	 * them on (reshapes, casts to an integer, broadcasts, slices, where of two such, + and - of two such). An index from such a source needs no guard */
	/* (round 96) step k holds no NaN, provably: where(a == a, a, v) (NaN replaced) with v not NaN, a FULL of a value that is not NaN, and their
	 * reshapes, slices, casts and pads of a value that is not NaN (topk() needs no NaN flag for it: the device sampler's sort) */
	bool no_nan(int32_t k, int depth = 0)
	{
		if (k < 0 || depth > 12) return false;
		const sk_step &s = p->steps[k];
		if (s.kind != SK_STEP_OP) return false;
		switch (s.op) {
		case SKOP_FULL: return !is_floatish(s.dtype) || !std::isnan(s.fv);
		case SKOP_PAD: return (!is_floatish(s.dtype) || !std::isnan(s.fv)) && no_nan(s.operands[0], depth + 1);
		case SKOP_RESHAPE: case SKOP_CONTIGUOUS: case SKOP_BROADCAST_TO: case SKOP_SLICE: case SKOP_PERMUTE_DIMS: case SKOP_FLIP: case SKOP_CAST:
		case SKOP_MAX: case SKOP_TOPK_VALUES:
			return !is_floatish(p->steps[s.operands[0]].dtype) || no_nan(s.operands[0], depth + 1);
		case SKOP_WHERE: {
			if (no_nan(s.operands[1], depth + 1) && no_nan(s.operands[2], depth + 1)) return true;
			const sk_step &c = p->steps[s.operands[0]];
			return c.kind == SK_STEP_OP && c.op == SKOP_EQUAL && c.noperands == 2 && c.operands[0] == c.operands[1] && c.operands[0] == s.operands[1]
				&& no_nan(s.operands[2], depth + 1);
		}
		default: return false;
		}
	}

	bool range_of(int32_t k, int64_t &lo, int64_t &hi, int depth = 0)
	{
		if (k < 0 || depth > 12) return false;
		const sk_step &s = p->steps[k];
		if (s.has_range == 1) { lo = s.lo; hi = s.hi; return true; }   /* (round 96: libskein's analysis, e.g. counts, sums of Bool casts, minimums) */
		if (s.kind != SK_STEP_OP) return false;
		int64_t a0, a1, b0, b1;
		switch (s.op) {
		case SKOP_ARANGE:
			if (s.niv < 4 || s.iv[3] || s.iv[2] == 0) return false;
			{ int64_t n = s.iv[2] > 0 ? (s.iv[1] - s.iv[0] + s.iv[2] - 1) / s.iv[2] : (s.iv[0] - s.iv[1] - s.iv[2] - 1) / -s.iv[2]; if (n <= 0) return false;
			  int64_t last = s.iv[0] + (n - 1) * s.iv[2]; lo = std::min(s.iv[0], last); hi = std::max(s.iv[0], last); return true; }
		case SKOP_TOPK_INDICES: {
			const sk_step &x = p->steps[s.operands[0]];
			int64_t ax = s.iv[1] < 0 ? s.iv[1] + x.ndim : s.iv[1];
			if (ax < 0 || ax >= x.ndim || x.dims[ax] <= 0) return false;
			lo = 0; hi = x.dims[ax] - 1; return true;
		}
		case SKOP_FULL:
			if (is_floatish(s.dtype) || s.dtype == SK_FLOAT64 || (int)s.niv <= s.ndim) return false;
			lo = hi = s.iv[s.ndim]; return true;
		case SKOP_CAST: if (is_floatish(s.dtype) || s.dtype == SK_FLOAT64 || s.dtype == SK_BOOL) return false; /* fallthrough */
		case SKOP_RESHAPE: case SKOP_CONTIGUOUS: case SKOP_BROADCAST_TO: case SKOP_SLICE: case SKOP_PERMUTE_DIMS: case SKOP_FLIP:
			return range_of(s.operands[0], lo, hi, depth + 1);
		case SKOP_WHERE:
			if (!range_of(s.operands[1], a0, a1, depth + 1) || !range_of(s.operands[2], b0, b1, depth + 1)) return false;
			lo = std::min(a0, b0); hi = std::max(a1, b1); return true;
		case SKOP_ADD: case SKOP_SUB:
			if (!range_of(s.operands[0], a0, a1, depth + 1) || !range_of(s.operands[1], b0, b1, depth + 1)) return false;
			if (s.op == SKOP_ADD) { lo = a0 + b0; hi = a1 + b1; } else { lo = a0 - b1; hi = a1 - b0; }
			return true;
		default: return false;
		}
	}
	/* (round 96) tables only looked up in (every reader a take() of rows, the table itself or through one cast to a float dtype): read where they
	 * are in host memory, mapped for the device, the rows gathered there by the indices, wherever those are (with token ids on the device, a decode
	 * step needs nothing from the host). Which tables: libskein's decision (sk_program.param_mapped; cleanup 6). Where the device cannot map host
	 * memory: uploaded as before. lookup[k]: 1 for such a table, 2 for its cast */
	std::vector<int8_t> lookup;
	std::map<int32_t, ggml_tensor *> mapped_tabs;
	ggml_tensor *mapped(int32_t k)
	{
		auto it = mapped_tabs.find(k);
		if (it != mapped_tabs.end()) return it->second;
		const sk_step &x = p->steps[k];
		if (!pl->mctx) { ggml_init_params mp = { 64 * ggml_tensor_overhead(), nullptr, true }; pl->mctx = ggml_init(mp); }
		ggml_tensor *t = ggml_new_tensor_2d(pl->mctx, gtype(x.dtype), x.dims[1], x.dims[0]);
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (!check) {
			const uint8_t *b = param_gt(p, k) ? nullptr : param_bytes(p, k);   /* (a table on the device already: read there, its host copy never registered) */
			const size_t n = ggml_nbytes(t);
			if (!b || n < SK_MAPPED_LOOKUP_MIN_BYTES || skein_host_map(b, n) != 0) return mapped_tabs[k] = nullptr;   /* (not mapped: uploaded as any weight) */
			pl->hmaps.push_back({ b, n });
			const uint8_t *base = (const uint8_t *)((uintptr_t)b & ~(uintptr_t)63);   /* (a buffer starts aligned: the table where it is, inside it) */
			ggml_backend_buffer_t hb = ggml_backend_cpu_buffer_from_ptr((void *)base, n + (size_t)(b - base));
			pl->mbufs.push_back(hb);
			t->data = (void *)b; t->buffer = hb;
		}
#endif
		return mapped_tabs[k] = t;
	}
	/* (cleanup 6) the tables libskein keeps in host memory for the device to read where they are (sk_program.param_mapped: its decision, from the
	 * program's lookups and their indices), and the casts through which a block-quantised one's rows are read: lookup[k] 1 for the table, 2 for a
	 * cast of it. A table the plugin cannot read so (its dtype, more rows than a Float32 guard indexes exactly) is held as a weight */
	void find_lookups()
	{
		lookup.assign(p->nsteps, 0);
		if (!pl->map_lookups || !p->param_mapped) return;
		std::vector<std::vector<int32_t>> rd(p->nsteps);   /* per step: its readers */
		for (uint32_t i = 0; i < p->nsteps; i++) for (uint32_t j = 0; j < p->steps[i].noperands; j++) if (p->steps[i].operands[j] >= 0) rd[p->steps[i].operands[j]].push_back((int32_t)i);
		for (uint32_t k = 0; k < p->nsteps; k++) {
			const sk_step &x = p->steps[k];
			if (x.kind != SK_STEP_PARAM || x.index < 0 || (uint32_t)x.index >= p->nparams || !p->param_mapped[x.index]) continue;
			/* (ternary round 3) a block-quantised table too (a GGUF file's token embeddings: Q2_0, Q4_K, Q6_K ...), read through its dequantisation:
			 * ggml-cuda's get_rows dequantises the rows it takes. Before, it was looked up on the host (libskein's front), and a token on the device was read
			 * back each step: the device loop waited for every step before it queued the next (bonsai-2 27B B = 1 on the RTX PRO 6000: 112.4 -> 116.7 tok/s) */
			const bool qtab = SK_DTYPE_IS_QUANT(x.dtype) && gtype(x.dtype) != GGML_TYPE_COUNT && ggml_is_quantized(gtype(x.dtype));
			if (x.ndim != 2 || x.dims[0] <= 0 || x.dims[1] <= 0 || (x.dtype != SK_FLOAT32 && x.dtype != SK_FLOAT16 && x.dtype != SK_BFLOAT16 && !qtab)) continue;
			if (x.dims[0] > (int64_t(1) << 24)) continue;   /* (rows indexed in Float32 by a guard: exact to 2^24) */
			if (!check && !param_bytes(p, k)) continue;
			lookup[k] = 1;
			for (int32_t r : rd[k]) if (p->steps[r].kind == SK_STEP_OP && p->steps[r].op == SKOP_CAST) lookup[r] = 2;
		}
	}
	/* (round 96) step k is one integer computed on the host from shapes, scalars and host inputs only (Plan::scalar_checks) */
	bool host_scalar(int32_t k, int depth = 0)
	{
		const sk_step &x = p->steps[k];
		if (depth > 8 || x.ndim < 0 || is_floatish(x.dtype) || x.dtype == SK_FLOAT64 || x.dtype == SK_BOOL) return false;
		int64_t n = 1;
		for (int a = 0; a < x.ndim; a++) n *= x.dims[a];
		if (n != 1) return false;
		if (x.has_range == 1 && x.lo == x.hi) return true;
		if (x.kind == SK_STEP_INPUT) return true;
		if (x.kind != SK_STEP_OP) return false;
		switch (x.op) {
		case SKOP_CONSTANT: return x.ndim == 0;
		case SKOP_RESHAPE: case SKOP_CONTIGUOUS: case SKOP_BROADCAST_TO: case SKOP_CAST: return host_scalar(x.operands[0], depth + 1);
		case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: return host_scalar(x.operands[0], depth + 1) && host_scalar(x.operands[1], depth + 1);
		default: return false;
		}
	}
	std::map<int32_t, int64_t> argmax_n;   /* (round 96) steps that are an argmax (argmax()): the length of the rows */
	int64_t argmax_last_n = 0;
	/* (round 96) what a run's output k holds, proven: libskein's range of the step, or the rule of an argmax as skein-std writes it (the first
	 * largest, or for a row with a NaN its first NaN: where(r == n, first NaN, r), always a valid index, [0, n - 1]; scalar *ks: a CONSTANT
	 * that must be n at the run, or -1) */
	bool out_range(int32_t k, int64_t &lo, int64_t &hi, int32_t *ks)
	{
		*ks = -1;
		auto at = [&](int32_t q) -> const sk_step & { return p->steps[q]; };
		auto op = [&](int32_t q, int o) { return at(q).kind == SK_STEP_OP && at(q).op == o; };
		while (op(k, SKOP_RESHAPE) || (op(k, SKOP_CAST) && !is_floatish(at(k).dtype) && at(k).dtype != SK_FLOAT64 && at(k).dtype != SK_BOOL && !argmax_n.count(k))) k = at(k).operands[0];
		if (op(k, SKOP_WHERE) && op(at(k).operands[0], SKOP_EQUAL)) {
			const sk_step &w = at(k), &e = at(w.operands[0]);
			auto r = argmax_n.find(w.operands[2]), f = argmax_n.find(w.operands[1]);
			if (r != argmax_n.end() && f != argmax_n.end() && r->second == f->second && e.operands[0] == w.operands[2]) {
				const int64_t n = r->second;
				const sk_step &c = at(e.operands[1]);
				bool fixed = c.has_range == 1 && c.lo == n && c.hi == n;
				if (fixed || (op(e.operands[1], SKOP_CONSTANT) && c.ndim == 0)) { if (!fixed) *ks = c.index; lo = 0; hi = n - 1; return true; }
			}
		}
		if (at(k).has_range == 1) { lo = at(k).lo; hi = at(k).hi; return true; }
		return false;
	}
	std::set<int32_t> topk_flagged;   /* topk()'s operands whose NaN count is a flag already (its values and indices are two steps) */
	std::map<std::array<int64_t, 4>, std::pair<ggml_tensor *, ggml_tensor *>> topk_sorted;   /* (operand, k, axis, largest) -> its rows and their argsort: one sort for both parts */
	/* what step k computes, written out down to its leaves (the program's inputs and captured tensors by their step): two steps of the same key
	 * hold the same values (a model computes the same positions once per layer) */
	std::string expr_key(int32_t k, int depth = 0)
	{
		const sk_step &s = p->steps[k];
		if (s.kind != SK_STEP_OP || depth > 12 || s.nattrs || s.ndim < 0) return "#" + std::to_string(k);
		char fv[48]; snprintf(fv, sizeof fv, "%a", s.fv);
		std::string r = "(" + std::to_string(s.op) + ":" + std::to_string(s.dtype) + ":" + std::to_string(s.index) + ":" + fv;
		for (int a = 0; a < s.ndim && a < SK_MAX_NDIM; a++) r += "," + std::to_string(s.dims[a]);
		r += "|";
		for (uint32_t i = 0; i < s.niv; i++) r += std::to_string(s.iv[i]) + ",";
		for (uint32_t j = 0; j < s.noperands; j++) r += " " + expr_key(s.operands[j], depth + 1);
		return r + ")";
	}
	std::map<std::pair<std::string, int64_t>, ggml_tensor *> rows_made;   /* rows_index() per index (expr_key) and axis length: one guard however many read it */
	std::map<std::string, ggml_tensor *> adamw_prm;   /* (widen round 12) AdamW's parameter vector per step t and hyperparameters: one for every update */
	ggml_tensor *rows_index(int32_t k, ggml_tensor *t, int64_t dim, const char *fn = "take")
	{
		std::pair<std::string, int64_t> key{ expr_key(k), dim };
		auto memo = rows_made.find(key);
		if (memo != rows_made.end() && ggml_nelements(memo->second) == ggml_nelements(t)) return memo->second;
		ggml_tensor *r = rows_index_(k, t, dim, fn);
		rows_made[key] = r;
		return r;
	}
	ggml_tensor *rows_index_(int32_t k, ggml_tensor *t, int64_t dim, const char *fn)
	{
		t = cont(ggml_reshape_1d(g, cont(t), ggml_nelements(t)));
		const sk_step &x = p->steps[k];
		bool host = host_readable(p, k);
		if (host) pl->index_checks.push_back({ k, dim });
		else if (x.kind == SK_STEP_PARAM && (x.dtype == SK_INT64 || x.dtype == SK_INT32) && x.ndim >= 0) {   /* (captured indices: their values read here; all in
			                                                                                               * range, no guard) */
			const uint8_t *b = param_bytes(p, k);
			int64_t n = 1;
			for (int a = 0; a < x.ndim; a++) n *= x.dims[a] < 0 ? 0 : x.dims[a];
			bool ok = b != nullptr, neg = false;
			for (int64_t q = 0; ok && q < n; q++) { int64_t v = x.dtype == SK_INT64 ? ((const int64_t *)b)[q] : ((const int32_t *)b)[q]; ok = v >= -dim && v < dim; neg |= v < 0; }
			host = ok;
			/* none from the end: the indices as they are (round 72: through Float32, which the wrap below computes in, the element indices of a
			 * flattened weight past 2^24 were rounded: a checkpoint's embedding row 16384 read [e0, e0, e2, ...]) */
			if (ok && !neg) return t->type == GGML_TYPE_I32 ? t : ggml_cast(g, t, GGML_TYPE_I32);
		}   /* (inputs and captured indices: checked on the host before each run, so not guarded: a
		                                                    * captured weight's take() stays foldable, folded_weights.phpt) */
		int64_t lo, hi;
		bool known = range_of(k, lo, hi);
		if (known && lo >= 0 && hi < dim) return t->type == GGML_TYPE_I32 ? t : ggml_cast(g, t, GGML_TYPE_I32);   /* (in range by construction) */
		if (known && lo >= -dim && hi < dim) host = true;   /* (in range, some from the end: no guard) */
		if (!host && ggml_nelements(t) == 1 && host_scalar(k)) { pl->scalar_checks.push_back({ k, -dim, dim - 1, fn, dim }); host = true; }   /* (round 96) checked on the host */
		ggml_tensor *f = host ? f32(t) : guard(f32(t), (double)-dim, (double)(dim - 1), std::string(fn) + "(): an index computed in the graph is out of range for an axis of " + std::to_string(dim));
		return ggml_cast(g, ggml_add(g, f, ggml_scale(g, ggml_step(g, ggml_neg(g, f)), (float)dim)), GGML_TYPE_I32);
	}
	/* a weight computed from captured tensors only (an FP8 weight times its scales, block scales taken per row and column): its Float32 value made
	 * on the host once, when the plan is made (then shared by the plans of the model, as a dequantised weight is), not computed again at every run.
	 * Steps: captured tensors in host memory (their values in Float32), casts to Float32, reshapes, take() of captured indices, and +, -, *, / of
	 * Float32 values with broadcasting, each rounded as the reference rounds it. fold_key(): what it is made of ("" if a step is not of these) */
	std::string fold_key(int32_t k, int depth = 0)
	{
		const sk_step &s = p->steps[k];
		if (depth > 16 || s.ndim < 0 || s.ndim > SK_MAX_NDIM) return "";
		for (int a = 0; a < s.ndim; a++) if (s.dims[a] < 0) return "";
		if (s.kind == SK_STEP_PARAM) {
			if (param_gt(p, k)) return "";   /* (cleanup 11) a device tensor is not folded: its values are read when it runs, as a write to it changes them (the fold is made once, from bytes) */
			const uint8_t *b = param_bytes(p, k);
			if (!b && !check) return "";
			char key[48];
			if (b) snprintf(key, sizeof key, "P%d:%p", s.dtype, (const void *)b);
			else snprintf(key, sizeof key, "P%d:step%d", s.dtype, (int)k);   /* (checking, without the bytes: the step, not a null pointer that every
			                                                                    * such weight shares: round 72, the products of a checkpoint's weights
			                                                                    * read one another's folded weight, a mismatch or ggml's assertion) */
			return key;
		}
		if (s.kind != SK_STEP_OP) return "";
		std::string sub[2];
		for (uint32_t j = 0; j < s.noperands && j < 2; j++) if ((sub[j] = fold_key(s.operands[j], depth + 1)).empty()) return "";
		switch (s.op) {
		case SKOP_CAST: return s.dtype == SK_FLOAT32 ? "C(" + sub[0] + ")" : "";
		case SKOP_RESHAPE: case SKOP_CONTIGUOUS: {
			std::string d = "R";
			for (int a = 0; a < s.ndim; a++) d += std::to_string(s.dims[a]) + ",";
			return d + "(" + sub[0] + ")";
		}
		case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_DIV:
			if (s.dtype != SK_FLOAT32 || p->steps[s.operands[0]].dtype != SK_FLOAT32 || p->steps[s.operands[1]].dtype != SK_FLOAT32) return "";
			return std::string("B") + std::to_string(s.op) + "(" + sub[0] + "," + sub[1] + ")";
		case SKOP_TAKE:
			if (s.dtype != SK_FLOAT32 || p->steps[s.operands[1]].kind != SK_STEP_PARAM) return "";
			return "T" + std::to_string(s.iv[0]) + "(" + sub[0] + "," + sub[1] + ")";
		default: return "";
		}
	}
	struct HV { std::vector<float> v; std::vector<int64_t> shape; };
	HV fold_eval(int32_t k)
	{
		const sk_step &s = p->steps[k];
		HV o;
		o.shape.assign(s.dims, s.dims + s.ndim);
		int64_t n = 1;
		for (int64_t d : o.shape) n *= d;
		if (s.kind == SK_STEP_PARAM) {
			o.v.resize((size_t)n);
			convert_rows(s.dtype, param_bytes(p, k), SK_FLOAT32, (uint8_t *)o.v.data(), n, s.ndim ? s.dims[s.ndim - 1] : 1);
			return o;
		}
		if (s.op == SKOP_CAST || s.op == SKOP_RESHAPE || s.op == SKOP_CONTIGUOUS) { HV x = fold_eval(s.operands[0]); x.shape = o.shape; return x; }
		HV a = fold_eval(s.operands[0]), b = fold_eval(s.operands[1]);
		o.v.resize((size_t)n);
		if (s.op == SKOP_TAKE) {   /* x.shape[:ax] + idx.shape + x.shape[ax+1:] */
			int64_t ax = s.iv[0] < 0 ? s.iv[0] + (int64_t)a.shape.size() : s.iv[0], outer = 1, inner = 1, dim = a.shape[(size_t)ax], ni = (int64_t)b.v.size();
			for (int64_t q = 0; q < ax; q++) outer *= a.shape[(size_t)q];
			for (size_t q = (size_t)ax + 1; q < a.shape.size(); q++) inner *= a.shape[q];
			for (int64_t u = 0; u < outer; u++) for (int64_t j = 0; j < ni; j++) {
				int64_t ix = (int64_t)b.v[(size_t)j];
				if (ix < 0) ix += dim;
				if (ix < 0 || ix >= dim) ix = 0;   /* (out of bounds: the reference fails; not reached by the layouts that make these) */
				memcpy(&o.v[(size_t)((u * ni + j) * inner)], &a.v[(size_t)((u * dim + ix) * inner)], (size_t)inner * 4);
			}
			return o;
		}
		/* numpy's broadcast: per operand the stride of each result axis (0 where it is broadcast) */
		int nd = s.ndim;
		std::vector<int64_t> sa((size_t)nd, 0), sb((size_t)nd, 0);
		auto strides = [&](const HV &x, std::vector<int64_t> &st) {
			int xn = (int)x.shape.size();
			int64_t acc = 1;
			for (int q = xn - 1; q >= 0; q--) { int r = nd - xn + q; st[(size_t)r] = x.shape[(size_t)q] == 1 ? 0 : acc; acc *= x.shape[(size_t)q]; }
		};
		strides(a, sa); strides(b, sb);
		std::vector<int64_t> idx((size_t)nd, 0);
		int64_t ia = 0, ib = 0;
		for (int64_t e = 0; e < n; e++) {
			float x = a.v[(size_t)ia], y = b.v[(size_t)ib];
			o.v[(size_t)e] = s.op == SKOP_ADD ? x + y : s.op == SKOP_SUB ? x - y : s.op == SKOP_MUL ? x * y : x / y;
			for (int q = nd - 1; q >= 0; q--) {   /* (the next index: odometer) */
				ia += sa[(size_t)q]; ib += sb[(size_t)q];
				if (++idx[(size_t)q] < o.shape[(size_t)q]) break;
				ia -= sa[(size_t)q] * o.shape[(size_t)q]; ib -= sb[(size_t)q] * o.shape[(size_t)q]; idx[(size_t)q] = 0;
			}
		}
		return o;
	}
	/* step k's value as a Float32 weight of the plan made on the host (fold_key, fold_eval), nullptr if it is not made of captured tensors alone */
	ggml_tensor *folded(int32_t k)
	{
		std::string key = fold_key(k);
		if (key.empty()) return nullptr;
		key = "fold:" + key;
		auto memo = dq_made.find(key);
		if (memo != dq_made.end()) return memo->second;
		int64_t ne[4];
		if (!ne_of(p->steps[k], ne)) return nullptr;
		bool made = have_weight(GGML_TYPE_F32, ne, key);
		HostBytes h;
		if (!check && !made) {
			HV x = fold_eval(k);
			h.resize(x.v.size() * 4);
			memcpy(h.data(), x.v.data(), h.size());
		}
		return dq_made[key] = host_weight(GGML_TYPE_F32, ne, std::move(h), key);
	}
	/* the I32 indices start + 0 .. n - 1 of a 0-d or [1] integer start */
	/* the rows start .. start + n - 1 of an axis of dim (a dynamic slice's, update_slice's: guarded, they must lie in the axis; a slice's negative
	 * start counts from the end, as the reference's) */
	ggml_tensor *run_of(ggml_tensor *start, int64_t n, int64_t dim, bool from_end, const char *fn)
	{
		ggml_tensor *f = ggml_reshape_1d(g, f32(cont(start)), 1);
		if (from_end) f = ggml_add(g, f, ggml_scale(g, ggml_step(g, ggml_neg(g, f)), (float)dim));
		f = guard(f, 0.0, (double)(dim - n), std::string(fn) + "(): a start computed in the graph puts the region of " + std::to_string(n) + " outside an axis of " + std::to_string(dim));
		return ggml_cast(g, ggml_add(g, ggml_arange(g, 0.0f, (float)n, 1.0f), f), GGML_TYPE_I32);
	}
	/* t in the shape ne: a reshape, or for a strided view a view of the same memory when the strides allow it (numpy's reshape without a copy),
	 * else a copy */
	ggml_tensor *shaped(ggml_tensor *t, const int64_t ne[4])
	{
		if (ggml_is_contiguous(t)) return ggml_reshape_4d(g, t, ne[0], ne[1], ne[2], ne[3]);
		int64_t od[4], os[4], nd_[4] = { ne[3], ne[2], ne[1], ne[0] }, ns[4];   /* slowest first */
		int on = 0;
		for (int a = 3; a >= 0; a--) if (t->ne[a] != 1) { od[on] = t->ne[a]; os[on] = (int64_t)t->nb[a]; on++; }
		int oi = 0, oj = 1, ni = 0, nj = 1;
		bool ok = true;
		while (ok && ni < 4 && oi < on) {
			int64_t np = nd_[ni], op = od[oi];
			while (np != op) { if (np < op) { if (nj >= 4) { ok = false; break; } np *= nd_[nj++]; } else { if (oj >= on) { ok = false; break; } op *= od[oj++]; } }
			if (!ok) break;
			for (int k = oi; k < oj - 1; k++) if (os[k] != od[k + 1] * os[k + 1]) ok = false;
			ns[nj - 1] = os[oj - 1];
			for (int k = nj - 1; k > ni; k--) ns[k - 1] = ns[k] * nd_[k];
			ni = nj++; oi = oj++;
		}
		if (ok) {
			int last = ni - 1;   /* new dimensions of 1 after the matched ones: strides of the last */
			for (int k = ni; k < 4; k++) ns[k] = last >= 0 ? ns[last] : (int64_t)ggml_element_size(t);
			if (ns[3] == (int64_t)ggml_element_size(t))
				return ggml_view_4d(g, t, ne[0], ne[1], ne[2], ne[3], (size_t)ns[2], (size_t)ns[1], (size_t)ns[0], 0);
		}
		return ggml_reshape_4d(g, ggml_cont(g, t), ne[0], ne[1], ne[2], ne[3]);
	}
	ggml_tensor *shape_tmpl(const int64_t ne[4], ggml_type t = GGML_TYPE_F32) { return ggml_new_tensor_4d(g, t, ne[0], ne[1], ne[2], ne[3]); }

	/* a host-made weight of the plan (Float32, or a GGUF block type), shape ne, bytes */
	/* whether the device holds this host-made weight already (another plan of the same weights made it): its bytes need not be made again (a
	 * dequantised 1B model: 10 s a plan). The entry is held, and the plan is one of the weight's readers from here on, so the plan finds it when
	 * its weights are placed. (compiler 4) Held only, the entry went when the last plan that read it went between this plan's compile_begin and
	 * its compile_finish (a model placed again: its old plan freed after the new one was begun), and the weight was placed with no bytes: a
	 * joined gate and up product of uninitialised memory (skein-std ProjectTest, step 8) */
	bool bake_ok = true;
	bool have_weight(ggml_type type, const int64_t ne[4], const std::string &key)
	{
		if (check || key.empty()) return false;
		std::string k = std::to_string(pl->dev) + "|" + key + "|" + std::to_string((int)type) + "|" + std::to_string(ne[0] * ne[1] * ne[2] * ne[3]);
		std::lock_guard<std::mutex> lk(wcache_mu);
		auto it = wcache.find(k);
		if (it == wcache.end()) return false;
		std::shared_ptr<WBuf> h = it->second.owner.lock();
		if (!h) return false;
		pl->held.push_back(h);
		if (it->second.ti < h->readers.size()) { h->readers[it->second.ti]++; pl->vouch.push_back({ h.get(), it->second.ti }); }   /* (plan_gone() counts it off) */
		return true;
	}

	ggml_tensor *host_weight(ggml_type type, const int64_t ne[4], HostBytes &&bytes, const std::string &key = "")
	{
		HostFill f;
		if (!bytes.empty()) { auto h = std::make_shared<HostBytes>(std::move(bytes)); f = [h](uint8_t *d) { memcpy(d, h->data(), h->size()); HostBytes().swap(*h); }; }
		bake_ok = false;   /* (its bytes were made already: no fill that can make them again) */
		ggml_tensor *r = host_weight(type, ne, std::move(f), key);
		bake_ok = true;
		return r;
	}
	/* a weight written by fill when it is uploaded (large ones: dequantised, widened, repacked); fill captures what it reads by value */
	ggml_tensor *host_weight(ggml_type type, const int64_t ne[4], HostFill &&fill, const std::string &key = "")
	{
		ggml_tensor *t = ggml_new_tensor_4d(w, type, ne[0], ne[1], ne[2], ne[3]);
		if (!key.empty() && !check) pl->wkey[t] = std::to_string(pl->dev) + "|" + key + "|" + std::to_string((int)type) + "|" + std::to_string(ggml_nelements(t));
		if (!check && !tl_bake_srcs.empty() && bake_ok && !key.empty()) {   /* (cleanup 11) baked from device tensors: named, to be made again when they are written */
			const std::string &wk = pl->wkey[t];
			Plan::Baked b{ wk, t, {} };
			for (GT *g : tl_bake_srcs) b.srcs.push_back({ g, g->wver });
			{
				std::lock_guard<std::mutex> bk(bake_mu);
				if (fill && !bake_reg.count(wk)) bake_reg[wk] = { tl_bake_srcs, fill };   /* (a weight a plan found made already: that plan's fill) */
			}
			pl->baked.push_back(std::move(b));
		}
		tl_bake_srcs.clear();
		pl->wdata.emplace_back((int32_t)pl->wdata.size(), check ? HostFill() : std::move(fill));
		ggml_set_name(t, ("w" + std::to_string(pl->wdata.size() - 1)).c_str());
		return t;
	}

	/* elementwise binary, numpy broadcasting, in Float32 */
	/* n if this device's ggml runs it, else nullptr */
	ggml_backend_t be = nullptr;
	ggml_tensor *runs(ggml_tensor *n) { return n && ggml_backend_supports_op(be, n) ? n : nullptr; }
#ifdef SKEIN_GGML_CUDA_KERNELS
	/* whether the device runs the plugin's Q4_K product (marlin.cu: tensor cores' fp16 mma, compute capability 7.5 and later, code in this build) */
	bool q4k_mma_dev()
	{
		static std::map<int, bool> ok;   /* (g_mu) */
		auto it = ok.find(pl->dev);
		if (it == ok.end()) it = ok.emplace(pl->dev, skein_q4k_mma_available(be)).first;
		return it->second;
	}
#endif
	/* fn(x) in the dtype dt: on x as it is when it has that type (ggml computes in Float32 and rounds once, as the cast of the Float32 result does) */
	template <typename F> ggml_tensor *un(int dt, ggml_tensor *x, F fn)
	{
		/* (ternary round 10) ggml-cuda's unary kernels read any strides (elements adjacent): a view (a slice of a joined product's rows, the
		 * attention's gate) read as it is, not copied first. Elsewhere contiguous sources */
		auto src = [&](ggml_tensor *t) { return cuda && t->nb[0] == ggml_type_size(t->type) && ggml_blck_size(t->type) == 1 ? t : cont(t); };
		if (x->type == GGML_TYPE_F16 && gtype(dt) == GGML_TYPE_F16)
			if (ggml_tensor *r = runs(fn(src(x)))) return r;
		return as_dt(fn(src(f32(x))), dt);
	}
	ggml_tensor *binop(int op, ggml_tensor *a, ggml_tensor *b, const int64_t ne[4], int dt = SK_FLOAT32)
	{
		if (a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16 && gtype(dt) == GGML_TYPE_F16) {
			ggml_tensor *a16 = a, *b16 = b;
			bool af = a->ne[0] == ne[0] && a->ne[1] == ne[1] && a->ne[2] == ne[2] && a->ne[3] == ne[3];
			if (!af && (op == SKOP_ADD || op == SKOP_MUL)) std::swap(a16, b16);
			bool a16f = a16->ne[0] == ne[0] && a16->ne[1] == ne[1] && a16->ne[2] == ne[2] && a16->ne[3] == ne[3];
			if (a16f && ggml_can_repeat(b16, a16)) {
				ggml_tensor *r = op == SKOP_ADD ? ggml_add(g, a16, b16) : op == SKOP_SUB ? ggml_sub(g, a16, b16) : op == SKOP_MUL ? ggml_mul(g, a16, b16) : ggml_div(g, a16, b16);
				if (runs(r)) return r;
			}
		}
		bool a_full = a->ne[0] == ne[0] && a->ne[1] == ne[1] && a->ne[2] == ne[2] && a->ne[3] == ne[3];
		bool b_full = b->ne[0] == ne[0] && b->ne[1] == ne[1] && b->ne[2] == ne[2] && b->ne[3] == ne[3];
		if (!a_full && b_full && (op == SKOP_ADD || op == SKOP_MUL)) std::swap(a, b), std::swap(a_full, b_full);
		a = f32(a);   /* (the result's type is a's: Float32) */
		if (!a_full) a = rep(a, shape_tmpl(ne));
		auto mk = [&](ggml_tensor *x, ggml_tensor *y) {
			switch (op) {
			case SKOP_ADD: return ggml_add(g, x, y);
			case SKOP_SUB: return ggml_sub(g, x, y);
			case SKOP_MUL: return ggml_mul(g, x, y);
			default: return ggml_div(g, x, y);
			}
		};
		/* a Float16 b read as it is: the kernel widens it on load (exact), no copy into Float32 first */
		if (b->type == GGML_TYPE_F16 && ggml_can_repeat(b, a) && !cuda && !cpu) if (ggml_tensor *r = runs(mk(a, b))) return r;
		b = f32(b);
		if (!ggml_can_repeat(b, a)) b = rep(b, shape_tmpl(ne));
		return mk(a, b);
	}

	bool is_const_zero(int32_t slot)
	{
		const sk_step &s = p->steps[slot];
		return s.kind == SK_STEP_OP && s.op == SKOP_CONSTANT && false;   /* values are run-time: a scalar is never known here */
	}

	/* whether a Float64 value of step k is read only by casts to Float32: held as Float32, the cast's rounding is the one made where it is held */
	bool f64_ok(int32_t k)
	{
		for (uint32_t j = k + 1; j < p->nsteps; j++)
			for (uint32_t q = 0; q < p->steps[j].noperands; q++)
				if (p->steps[j].operands[q] == k && !(p->steps[j].kind == SK_STEP_OP && p->steps[j].op == SKOP_CAST && p->steps[j].dtype == SK_FLOAT32)) return false;
		for (uint32_t q = 0; q < p->noutputs; q++) if (p->outputs[q] == k) return false;
		return true;
	}
	std::map<std::pair<int32_t, int>, Val> conv;   /* converted(): per weight and dtype */
	/* a captured tensor of a dtype ggml does not hold as it is, converted on the host once, when the plan is made (sk_convert: the conversion of every
	 * backend), into the dtype `to` held as held(to): its own dtype, or the target of the cast that reads it */
	Val converted(int32_t k, int to)
	{
		Val &c = conv[{ k, to }];
		if (c.t) return c;
		const sk_step &s = p->steps[k];
		int64_t ne[4];
		if (!ne_of(s, ne)) return {};
		const uint8_t *b = param_bytes(p, k);
		std::shared_ptr<std::vector<uint8_t>> fetched = param_host_keep(p, k);   /* (a weight on one of ggml's devices: the host copy b points into) */
		GT *fg = fetched ? param_gt(p, k) : nullptr;   /* (what names the weight: its host bytes, or the device tensor's serial number) */
		if (!b && !check) { no("a weight of dtype %d that is not in host memory", s.dtype); return {}; }
		ggml_type gt_ = gtype(to);
		if (gt_ == GGML_TYPE_COUNT) { no("a weight of dtype %d (ggml holds no %s)", s.dtype, sk_dtype_name((sk_dtype)to)); return {}; }   /* (round 76: UInt64 asserted in ggml) */
		int64_t n = ne[0] * ne[1] * ne[2] * ne[3];
		char key[64];
		if (fg) snprintf(key, sizeof key, "cv%d:gt%" PRIu64, to, fg->serial);
		else snprintf(key, sizeof key, "cv%d:%p", to, (const void *)b);
		bool made = have_weight(gt_, ne, key);
		uint64_t sb = sk_dtype_bytes((sk_dtype)s.dtype, ne[0]), db = sk_dtype_bytes((sk_dtype)held(to), ne[0]);
		HostFill h;
		/* (0.1.0-beta2) into the cast's own dtype first, then into the dtype it is held as: the cast's meaning is its dtype's (Complex64 to Bool
		 * reads the imaginary part, Float64 to Int8 wraps to 8 bits), not the held dtype's (Float32, Int32) */
		if (!made) h = [n, row = ne[0], from = s.dtype, b, fetched, sb, db, to, hto = held(to)](uint8_t *d) {
			par_for(n, row, [&](int64_t lo, int64_t hi) {
				if (to == hto) { convert_rows(from, b + lo / row * sb, hto, d + lo / row * db, hi - lo, row); return; }
				std::vector<uint8_t> mid((size_t)sk_dtype_bytes((sk_dtype)to, row) * (size_t)((hi - lo) / row) + 1);
				convert_rows(from, b + lo / row * sb, to, mid.data(), hi - lo, row);
				convert_rows(to, mid.data(), hto, d + lo / row * db, hi - lo, row);
			}); };
		return c = { host_weight(gt_, ne, std::move(h), key), to == SK_BOOL ? SK_BOOL : held(to) };
	}
	bool argmax(uint32_t i);
	/* (compiler 4) a rounded value that is stored is the rounded value for every reader, as in PyTorch */
	void twins_stored()
	{
		if (twin_view.empty() || !gf) return;
		auto base = [](ggml_tensor *t) { while (t && t->view_src) t = t->view_src; return t; };
		auto view = [](const ggml_tensor *t) { return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE; };
		std::set<ggml_tensor *> stored;   /* (read in its bytes by a node, or a result of the program) */
		const int n = ggml_graph_n_nodes(gf);
		for (int k = 0; k < n; k++) {
			ggml_tensor *t = ggml_graph_node(gf, k);
			if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) && twins.count(base(t))) stored.insert(base(t));
			if (view(t)) continue;
			for (int j = 0; j < GGML_MAX_SRC; j++) if (t->src[j] && twins.count(base(t->src[j]))) stored.insert(base(t->src[j]));
		}
		bool changed = false;
		for (auto &kv : twin_view) {
			if (!stored.count(kv.first)) continue;
			/* (compiler 4) a value rounded to BFloat16 or Float16 that a node reads in its bytes (a product, the plugin's kernels, a generated kernel)
			 * or that the program returns: its Float32 readers read it rounded too, not the Float32 before the rounding (widen round 6). One
			 * stored value read two ways made the chess step's weights NaN: its log softmax kernel took its max over the rounded logits, max's
			 * gradient compared the unrounded ones with it, no element was its row's max, and 0 / 0 went through the clip's norm. A value no
			 * node stores keeps its Float32 (within a chain of element-wise operations, as a fused kernel's intermediate) */
			ggml_tensor *c = own_convert(kv.first, GGML_TYPE_F32);
			if (!c) c = ggml_cast(g, kv.first, GGML_TYPE_F32);
			kv.second->view_src = c;
			kv.second->src[0] = c;
			for (int d = 0; d < GGML_MAX_DIMS; d++) kv.second->nb[d] = c->nb[d];   /* (the conversion's layout: contiguous) */
			changed = true;
		}
		if (!changed) return;
		std::vector<ggml_tensor *> order(gf->nodes, gf->nodes + n);
		ggml_graph_clear(gf);
		for (ggml_tensor *t : order) ggml_build_forward_expand(gf, t);
	}
	/* (compiler 4) the clip's sum of squares over every gradient (sumsq_chains(), sumsq()) */
	std::vector<char> mt_skip;
	std::unordered_map<int32_t, std::vector<int32_t>> mt_roots;
	void sumsq_chains();
	bool sumsq(uint32_t i, const std::vector<int32_t> &gs);
	ggml_tensor *quant_head(int32_t base, int64_t n, int64_t rows, int32_t reader = -1);
	/* (round 96) rms_norm(a + b) * w where the sum is a Float32 add of two values of one shape read nowhere yet: one own kernel makes the sum (still
	 * read by what follows: a transformer's residual stream) and the norm (Plan::add_norm_own). A rule of the graph, for every model with the pattern */
	bool add_norm(uint32_t i, const sk_step &s, ggml_tensor *wv)
	{
		const int32_t k = s.operands[0];
		const sk_step &x = p->steps[k];
		if (!pl->add_norm || x.kind != SK_STEP_OP || x.op != SKOP_ADD || x.dtype != SK_FLOAT32 || s.dtype != SK_FLOAT32 || attr_i(s, "cast_before_scale", 0)) return false;
		ggml_tensor *ad = v[k].t;
		if (!ad || ad->op != GGML_OP_ADD || ad->type != GGML_TYPE_F32 || early.count(ad)) return false;
		for (uint32_t j = (uint32_t)k + 1; j < i; j++) for (uint32_t q = 0; q < p->steps[j].noperands; q++) if (p->steps[j].operands[q] == k) return false;   /* (read already) */
		ggml_tensor *a = ad->src[0], *b = ad->src[1];
		if (!a || !b || !ggml_are_same_shape(a, b) || !ggml_are_same_shape(a, ad) || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) return false;
		const int64_t H = ad->ne[0], R = ggml_nelements(ad) / H;
		if (wv && (wv->type != GGML_TYPE_F32 || ggml_nelements(wv) != H || !ggml_is_contiguous(wv))) return false;
		ggml_tensor *args[3] = { ggml_reshape_2d(g, cont(a), H, R), ggml_reshape_2d(g, cont(b), H, R), wv };
		ggml_tensor *f = ggml_custom_4d(g, GGML_TYPE_F32, H, R, 2, 1, args, wv ? 3 : 2, own_op_cpu, 1, &add_norm_own);
		const float eps = (float)attr_f(s, "eps", 1e-6);
		memcpy((char *)f->op_params + 56, &eps, 4);
		pl->own_ops = true;
		int64_t nk[4], ni[4];
		if (!ne_of(x, nk) || !ne_of(s, ni)) return false;
		v[k] = { shaped(ggml_view_2d(g, f, H, R, f->nb[1], 0), nk), SK_FLOAT32 };
		v[i] = { shaped(ggml_view_2d(g, f, H, R, f->nb[1], f->nb[2]), ni), SK_FLOAT32 };
		return true;
	}
	bool slot_reset(uint32_t i);
	bool moe_router(uint32_t i);
	ggml_cgraph *gf = nullptr;            /* the plan's graph: some patterns expand their nodes early, in the order ggml's fusions want */
	std::map<int32_t, Val> pre;           /* steps a pattern has made already */
	std::set<ggml_tensor *> early;        /* nodes expanded into the graph during the translation (their readers may follow them at once) */
	std::map<std::pair<ggml_tensor *, int64_t>, ggml_tensor *> expert_act;   /* the experts' products' activation, per source */
	bool step(uint32_t i);
	bool named(uint32_t i, const sk_step &s);
	bool gen_kernel(uint32_t i, const sk_step &s);
};

/* the permutation of our axes as ggml_permute's arguments: our axis a is ggml dim n-1-a; result dim k (ggml) takes source dim ... */
ggml_tensor *permute(Tr &tr, ggml_tensor *x, int nd, const int64_t *axes, const int64_t *dims = nullptr)
{
	if (nd > 4) {   /* (held as 4, the outermost merged: one axis moved at a time to its place, each a permutation of 4 groups: the axes before it,
		             * those it passes, the axis, those after; dims: the source's) */
		if (!dims) return nullptr;
		std::vector<int64_t> cur, cd(dims, dims + nd);
		for (int a = 0; a < nd; a++) cur.push_back(a);
		ggml_tensor *t = tr.cont(x);
		static const int64_t swap12[4] = { 0, 2, 1, 3 };
		for (int i = 0; i < nd; i++) {
			int j = i;
			while (cur[(size_t)j] != axes[i]) j++;
			if (j == i) continue;
			auto prod = [&](int lo, int hi) { int64_t q = 1; for (int a = lo; a < hi; a++) q *= cd[(size_t)a]; return q; };
			t = permute(tr, ggml_reshape_4d(tr.g, t, prod(j + 1, nd), cd[(size_t)j], prod(i, j), prod(0, i)), 4, swap12);
			std::rotate(cur.begin() + i, cur.begin() + j, cur.begin() + j + 1);
			std::rotate(cd.begin() + i, cd.begin() + j, cd.begin() + j + 1);
		}
		return t;
	}
	int ax[4] = { 0, 1, 2, 3 };
	/* result (ours) axis i = source axis axes[i]; in ggml: result dim (nd-1-i) = source dim (nd-1-axes[i]); ggml_permute(a, p0..p3): source dim j goes to result dim p_j */
	for (int i = 0; i < nd; i++) ax[nd - 1 - axes[i]] = nd - 1 - i;
	/* (0.1.0-beta2) ggml_permute() views x as if it were contiguous: a strided view (a slice of a transposed value) whose contiguous size runs past
	 * its source's memory asserted in ggml (view_offs + size <= the source's bytes); such a view copied first */
	if (ggml_is_quantized(x->type)) x = ggml_cast(tr.g, x, GGML_TYPE_F32);   /* (a dequantisation read by a permute, not by a product: its values; a device without the copy declines it) */
	if (x->view_src && x->view_offs + ggml_row_size(x->type, x->ne[0]) * (size_t)(x->ne[1] * x->ne[2] * x->ne[3]) > ggml_nbytes(x->view_src)) x = ggml_cont(tr.g, x);
	ggml_tensor *r = ggml_permute(tr.g, x, ax[0], ax[1], ax[2], ax[3]);
	/* (the inverse of a permuted view: that memory as it is. ggml_is_contiguous() passes any stride of an axis of 1, and ggml-cpu's binary
	 * operations assert their first stride is the element's: such a view copied, round 56) */
	return ggml_is_contiguous(r) && r->nb[0] == ggml_type_size(r->type) ? r : ggml_cont(tr.g, r);
}

/* argmax as skein_std writes it (the first index of the largest): cast(-max(-where(equal(x, max(x, a)), iota, n), a)) over the last axis. ggml_argmax
 * returns an index of the largest but not always the first: its value m = x[argmax(x)] is exact, and the first index of m is the unique largest of
 * (x == m) * (n - iota), which ggml_argmax then finds exactly. */
/* (round 98) the argmax over the rows of y = matmul(x, permute(W)), W [n, K] a dense Float16 or BFloat16 weight of a vocabulary's size that nothing
 * but the argmax reads the product of (a model's output head under greedy decoding): the own operation of qhead.cu, which reads a 4-bit copy of W
 * (made once, when the plan's weights are; 4.625 bits a weight) and the dense rows of the few candidates only (docs/design/quant-head.md). Its
 * contract: the dense product's argmax in Float32 sums, except where a row's value is further below the largest than quant_head_sigmas standard
 * deviations of the copy's error in the copy's product; so not under numerics 'llama.cpp' or 'exact', nor at a matmul precision above what a
 * narrow weight's product takes. reader: the one step that reads the product (topk() of 1); none: the steps of skein-std's Argmax. nullptr: not this */
ggml_tensor *Tr::quant_head(int32_t base, int64_t n, int64_t rows, int32_t reader)
{
#ifdef SKEIN_GGML_CUDA_KERNELS
	if (!cuda || check || !pl->quant_head || p->numerics == SK_NUMERICS_LLAMACPP || p->numerics == SK_NUMERICS_EXACT || !q4k_mma_dev()) return nullptr;
	auto is = [&](int32_t k, int op) { return p->steps[k].kind == SK_STEP_OP && p->steps[k].op == op; };
	for (uint32_t r = 0; r < p->nsteps; r++) for (uint32_t j = 0; j < p->steps[r].noperands; j++)
		if (p->steps[r].operands[j] == base && (reader >= 0 ? (int32_t)r != reader : !is((int32_t)r, SKOP_MAX) && !is((int32_t)r, SKOP_EQUAL))) return nullptr;
	int32_t k = base;
	while (is(k, SKOP_CAST) || is(k, SKOP_RESHAPE)) { k = p->steps[k].operands[0]; if (uses[k] != 1) return nullptr; }
	if (!is(k, SKOP_MATMUL)) return nullptr;
	const sk_step &m = p->steps[k], &bs = p->steps[m.operands[1]];
	if (!is(m.operands[1], SKOP_PERMUTE_DIMS) || bs.ndim != 2 || bs.iv[0] != 1 || bs.iv[1] != 0) return nullptr;
	int32_t q = bs.operands[0];
	if (is(q, SKOP_CAST)) q = p->steps[q].operands[0];
	const sk_step &ws = p->steps[q];
	if (ws.kind != SK_STEP_PARAM || ws.ndim != 2 || (ws.dtype != SK_FLOAT16 && ws.dtype != SK_BFLOAT16)) return nullptr;
	const int64_t N = ws.dims[0], K = ws.dims[1];
	const bool bf16 = ws.dtype == SK_BFLOAT16;
	if (N != n || N < 32768 || K % 32 != 0 || sk_step_precision(p, &m) > (bf16 ? SK_PRECISION_MEDIUM : SK_PRECISION_HIGH)) return nullptr;
	const uint8_t *pb = param_bytes(p, q);
	ggml_tensor *wf = v[q].t, *xa = v[m.operands[0]].t;   /* (the activation as the product's operand: any number of rows, the 4-bit product 16 at a time) */
	if (!pb || !wf || !xa || wf->type != (bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F16) || ggml_nelements(xa) != K * rows) return nullptr;
	xa = ggml_reshape_2d(g, f32(cont(xa)), K, rows);
	const int64_t Np = skein_awq_rows(K, N);
	const size_t tail = skein_qhead_bytes(K, N) - 256;
	HostFill fill = [pb, bf16, K, N, Np, tail](uint8_t *d) {
		std::mutex mu;
		double worst = 0;
		par_for(Np, 1, [&](int64_t lo, int64_t hi) { double w = skein_qhead_quant((const uint16_t *)pb, bf16, d, K, N, lo, hi); std::lock_guard<std::mutex> lk(mu); worst = std::max(worst, w); }, K);
		memset(d + tail, 0, 256);
		float f = (float)worst;
		memcpy(d + tail, &f, 4);
	};
	int64_t wne[4] = { (int64_t)skein_qhead_bytes(K, N), 1, 1, 1 };
	char key[48]; snprintf(key, sizeof key, "qhead:%p", (const void *)pb);
	ggml_tensor *wq = host_weight(GGML_TYPE_I8, wne, std::move(fill), key);
	ggml_tensor *args[3] = { xa, wq, wf };
	pl->own_ops = true;
	pl->quant_heads++;
	return ggml_custom_4d(g, GGML_TYPE_F32, rows, 3, 1, 1, args, 3, own_op_cpu, 1, &quant_head_own[bf16 ? 1 : 0]);
#else
	return nullptr;
#endif
}

/* (compiler round 4) sk_backend.own_steps: the steps a translation finds computed inside an operation of its own that spans several (set while
 * g_own_steps translates a program to see; tl_own_steps declared above) */
static void own_step(int32_t k) { if (tl_own_steps && k >= 0 && (size_t)k < tl_own_steps->size()) (*tl_own_steps)[(size_t)k] = 1; }

#ifdef SKEIN_GGML_CUDA_KERNELS
/* (compiler 4) a sum of squares over many gradients, as the clip's norm adds it (Optimizer::updates(): ((s0 + s1) + s2) + ..., each s_k the sum
 * of every element of w_k w_k, w_k a gradient or its Float32 cast): its additions and the steps of each s_k are computed at the chain's last
 * addition by sumsq(), as torch's foreach norm does, in launches of many gradients. Each was a product, a column sum, a sum of a row and an
 * addition: about 600 launches of the chess step's 1,550. The steps are the plugin's own (no generated kernel takes them) */
void Tr::sumsq_chains()
{
	auto at = [&](int32_t k) -> const sk_step & { return p->steps[k]; };
	auto op = [&](int32_t k, int o) { return k >= 0 && at(k).kind == SK_STEP_OP && at(k).op == o; };
	auto scalar32 = [&](int32_t k) { return at(k).ndim == 0 && at(k).dtype == SK_FLOAT32; };
	/* a leaf: [cast to Float32 of] sum of all of mul(w, w), w = [cast to Float32 of] g; the gradient g (Float32, BFloat16 or Float16) or -1 */
	auto leaf = [&](int32_t k, std::vector<int32_t> &steps) -> int32_t {
		if (op(k, SKOP_CAST) && scalar32(k) && uses[k] == 1 && at(k).noperands == 1) { steps.push_back(k); k = at(k).operands[0]; }
		if (!op(k, SKOP_SUM) || !scalar32(k) || uses[k] != 1 || at(k).iv[1] == 0) return -1;
		steps.push_back(k);
		const int32_t m = at(k).operands[0];
		if (!op(m, SKOP_MUL) || at(m).noperands != 2 || at(m).operands[0] != at(m).operands[1] || at(m).dtype != SK_FLOAT32 || uses[m] != 1) return -1;
		steps.push_back(m);
		int32_t w = at(m).operands[0];
		if (op(w, SKOP_CAST) && at(w).dtype == SK_FLOAT32 && at(w).noperands == 1) w = at(w).operands[0];
		const int dt = at(w).dtype;
		if (dt != SK_FLOAT32 && dt != SK_BFLOAT16 && dt != SK_FLOAT16) return -1;
		for (int a = 0; a < at(w).ndim; a++) if (at(w).dims[a] < 0) return -1;
		return w;
	};
	std::vector<char> seen(p->nsteps, 0);
	for (int32_t i = (int32_t)p->nsteps - 1; i >= 0; i--) {
		if (seen[i] || !op(i, SKOP_ADD) || !scalar32(i) || at(i).noperands != 2) continue;
		std::vector<int32_t> gs, steps;
		int32_t cur = i;
		bool ok = true;
		for (;;) {
			const int32_t g = leaf(at(cur).operands[1], steps);
			if (g < 0) { ok = false; break; }
			gs.push_back(g);
			const int32_t l = at(cur).operands[0];
			if (op(l, SKOP_ADD) && scalar32(l) && uses[l] == 1 && at(l).noperands == 2) { steps.push_back(l); cur = l; continue; }
			const int32_t g0 = leaf(l, steps);
			if (g0 < 0) ok = false; else gs.push_back(g0);
			break;
		}
		for (int32_t k : steps) seen[k] = 1;
		if (!ok || gs.size() < 2) continue;
		std::reverse(gs.begin(), gs.end());
		own_step(i);
		for (int32_t k : steps) own_step(k);
		if (check) continue;
		if (mt_skip.empty()) mt_skip.assign(p->nsteps, 0);
		for (int32_t k : steps) mt_skip[k] = 1;
		mt_roots[i] = gs;
	}
}

extern "C" int64_t skein_vision_colsum_parts(int64_t n, int64_t c);
/* the sums of squares of the gradients gs, and their total in their order, into one buffer T: the per-tensor path's order bit for bit (VIS_SUMSQ,
 * vision.cu), MT_MAX gradients a launch (the chain's nodes kept together at the last of each group: group_together()) */
bool Tr::sumsq(uint32_t i, const std::vector<int32_t> &gs)
{
	constexpr size_t MT_MAX = 48;   /* (vision.cu's) */
	const int64_t count = (int64_t)gs.size();
	int64_t size = count + 1;
	std::vector<VisOp> ops(gs.size());
	std::vector<ggml_tensor *> xs(gs.size());
	for (size_t k = 0; k < gs.size(); k++) {
		ggml_tensor *x = v[gs[k]].t;
		if (!x) return no("sumsq: a gradient without a value");
		if (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_BF16 && x->type != GGML_TYPE_F16) x = f32(x);
		if (!ggml_is_contiguous(x)) x = ggml_cont(g, x);
		xs[k] = x;
		const int64_t n = ggml_nelements(x);
		int64_t C = 0;
		for (int64_t c = 1024; c >= 64 && !C; c /= 2) if (n % c == 0 && n / c >= 64) C = c;   /* (as SKOP_SUM's: its column sum of a value of every element) */
		VisOp &o = ops[k];
		o.kind = VIS_SUMSQ;
		o.sq[0] = n; o.sq[1] = C; o.sq[3] = (int64_t)k; o.sq[6] = count;
		if (C) {
			o.sq[2] = skein_vision_colsum_parts(n / C, C);
			o.sq[4] = size; size += C;
			if (o.sq[2] > 1) { o.sq[5] = size; size += o.sq[2] * C; }
		}
	}
	ggml_tensor *prev = nullptr;
	std::vector<ggml_tensor *> chunk;
	std::vector<const VisOp *> chunk_ops;
	for (size_t k = 0; k < gs.size(); k++) {
		pl->vis_ops.push_back(ops[k]);
		VisOp *o = &pl->vis_ops.back();
		ggml_tensor *args[1] = { xs[k] };
		prev = prev ? ggml_custom_inplace(g, prev, args, 1, own_op_cpu, 1, o) : ggml_custom_4d(g, GGML_TYPE_F32, size, 1, 1, 1, args, 1, own_op_cpu, 1, o);
		chunk.push_back(prev); chunk_ops.push_back(o);
		if (chunk.size() == MT_MAX || k + 1 == gs.size()) {
			o->group = chunk; o->group_ops = chunk_ops;
			bool cols = false, parts = false;
			for (const VisOp *c : chunk_ops) { cols = cols || c->sq[1] > 0; parts = parts || c->sq[2] > 1; }
			for (size_t q = 0; q + 1 < chunk_ops.size(); q++) const_cast<VisOp *>(chunk_ops[q])->filled = true;
			pl->mt_sumsq[1] += 1 + (int)cols + (int)parts;   /* (its launches: the parts, their finish, the rows) */
			chunk.clear(); chunk_ops.clear();
		}
	}
	pl->vis_ops.back().sq_total = true;
	pl->mt_sumsq[0] += (int)count;
	pl->mt_sumsq[1] += 1;
	pl->own_ops = true;
	v[i] = { ggml_view_1d(g, prev, 1, (size_t)count * sizeof(float)), SK_FLOAT32 };
	return true;
}
#endif

bool Tr::argmax(uint32_t i)
{
	auto at = [&](int32_t k) -> const sk_step & { return p->steps[k]; };
	auto is = [&](int32_t k, int op) { return at(k).kind == SK_STEP_OP && at(k).op == op; };
	const sk_step &c = at(i);
	if (!is(c.operands[0], SKOP_NEG)) return false;
	int32_t mx = at(c.operands[0]).operands[0];
	if (!is(mx, SKOP_MAX) || !is(at(mx).operands[0], SKOP_NEG)) return false;
	int32_t wh = at(at(mx).operands[0]).operands[0];
	if (!is(wh, SKOP_WHERE) || !is(at(wh).operands[0], SKOP_EQUAL)) return false;
	const sk_step &eq = at(at(wh).operands[0]);
	int32_t x = eq.operands[0];
	if (!is(eq.operands[1], SKOP_MAX) || at(eq.operands[1]).operands[0] != x || !v[x].t) return false;
	const sk_step &xs = at(x), &m1 = at(eq.operands[1]), &m2 = at(mx);
	int last = xs.ndim - 1;
	if (m1.niv != 3 || m1.iv[1] || m1.iv[2] != last || m2.niv != 3 || m2.iv[1] || m2.iv[2] != last) return false;
	int32_t ix = at(wh).operands[1];
	while (is(ix, SKOP_RESHAPE)) ix = at(ix).operands[0];
	if (!is(ix, SKOP_ARANGE) || at(ix).iv[3] || at(ix).iv[5] || at(ix).iv[0] != 0 || at(ix).iv[2] != 1) return false;
	int64_t n = xs.dims[last];
	argmax_last_n = n;
	if (tl_own_steps) {   /* (the steps of this argmax: what fusion leaves to it. The largest and the comparison with it, and where x is skein-std's test for NaN, that test) */
		for (int32_t k : { (int32_t)i, c.operands[0], mx, at(mx).operands[0], wh, at(wh).operands[0], eq.operands[1] }) own_step(k);
		if (is(x, SKOP_CAST) && is(at(x).operands[0], SKOP_EQUAL)) {
			const sk_step &e1 = at(at(x).operands[0]);
			own_step(x); own_step(at(x).operands[0]);
			if (is(e1.operands[0], SKOP_CAST) && is(at(e1.operands[0]).operands[0], SKOP_EQUAL)) { own_step(e1.operands[0]); own_step(at(e1.operands[0]).operands[0]); }
		}
	}
	ggml_tensor *t = f32(cont(v[x].t));
	int64_t rows = ggml_nelements(t) / n;
	if ((double)n * (double)rows >= (double)(1 << 24)) return false;   /* (positions held in Float32: exact below 2^24) */
	t = ggml_reshape_2d(g, t, n, rows);
#ifdef SKEIN_GGML_CUDA_KERNELS
	if (cuda && !check) {
		/* (round 85) ggml-cuda: one pass of the plugin's own kernel (gdn_slots.cu, skein_argmax) per row gives the first largest (n for a row with a
		 * NaN), the first NaN and the first value that is not NaN. Argmax's NaN rows (skein-std: the first index of cast(isnan(x)) == k, isnan as
		 * equal(cast(equal(x, x), Bool), k)) take theirs from the same pass: x's kernel result, with k read at run time */
		int32_t base = x, kst = -1;
		if (is(x, SKOP_CAST) && is(at(x).operands[0], SKOP_EQUAL)) {
			const sk_step &e1 = at(at(x).operands[0]);
			int32_t c1 = e1.operands[0], k1 = e1.operands[1];
			if (is(c1, SKOP_CAST) && is(at(c1).operands[0], SKOP_EQUAL) && is(k1, SKOP_CONSTANT) && at(k1).ndim == 0 && v[k1].t) {
				const sk_step &e0 = at(at(c1).operands[0]);
				int32_t y = e0.operands[0];
				if (e0.operands[1] == y && v[y].t && is_floatish(at(y).dtype) && at(y).ndim == xs.ndim) {
					bool same = true;
					for (int d = 0; d < xs.ndim; d++) same = same && at(y).dims[d] == xs.dims[d];
					if (same) { base = y; kst = k1; }
				}
			}
		}
		ggml_tensor *&res3 = argmax_own[base];
		if (!res3) res3 = quant_head(base, n, rows);
		if (!res3) {
			ggml_tensor *tb = base == x ? t : ggml_reshape_2d(g, f32(cont(v[base].t)), n, rows);
			ggml_tensor *args[1] = { tb };
			res3 = ggml_custom_4d(g, GGML_TYPE_F32, rows, 3, 1, 1, args, 1, own_op_cpu, 1, &argmax_own_op);
			pl->own_ops = true;
		}
		auto plane = [&](int j) { return ggml_view_1d(g, res3, rows, (size_t)j * rows * 4); };
		ggml_tensor *a;
		if (kst < 0) a = plane(0);
		else {   /* k ? the first value that is not NaN : the first NaN (k a Bool, 0 or 1) */
			ggml_tensor *k = ggml_reshape_1d(g, f32(cont(v[kst].t)), 1);
			a = ggml_add(g, plane(1), ggml_mul(g, ggml_sub(g, plane(2), plane(1)), k));
		}
		int64_t ne[4];
		if (!ne_of(c, ne)) return false;
		v[i] = { shaped(ggml_cast(g, ggml_cont(g, a), GGML_TYPE_I32), ne), SK_INT32 };
		return true;
	}
#endif
	/* an index of a largest value of each long row in two passes (ggml's argmax runs a row in one workgroup: 250 us for a vocabulary of 128k on
	 * the 3090): the rows of C values (C a power of two dividing n), then the best of their bests (a unique largest stays itself). Every row of a
	 * batch at once (a batched step's logits: the decomposition's select over [B, vocabulary] took 2.4 ms on the 27B at B = 8).
	 * Returns the index within each row (I32 [rows]) and the position in the whole (Float32 [1, rows]) */
	auto amax = [&](ggml_tensor *r) -> std::pair<ggml_tensor *, ggml_tensor *> {
		int64_t C = 0;
		for (int64_t c = 1024; c >= 64 && !C; c /= 2) if (n % c == 0 && n / c >= 2) C = c;
		ggml_tensor *base = ggml_scale(g, ggml_arange(g, 0.0f, (float)rows, 1.0f), (float)n);   /* [rows]: each row's first position */
		if (!C) {
			ggml_tensor *a = argmax0(g, r);
			return { a, ggml_reshape_2d(g, ggml_add(g, base, ggml_cast(g, a, GGML_TYPE_F32)), 1, rows) };
		}
		int64_t Rn = n / C;
		ggml_tensor *a1 = argmax0(g, ggml_reshape_2d(g, r, C, Rn * rows));   /* [Rn * rows] I32: within each part */
		ggml_tensor *at_ = ggml_add(g, ggml_scale(g, ggml_arange(g, 0.0f, (float)(Rn * rows), 1.0f), (float)C), ggml_cast(g, a1, GGML_TYPE_F32));   /* their positions, exact in Float32 */
		ggml_tensor *best = get_rows(g, ggml_reshape_2d(g, r, 1, n * rows), ggml_cast(g, at_, GGML_TYPE_I32));   /* [1, Rn * rows] */
		ggml_tensor *a2 = argmax0(g, ggml_reshape_2d(g, best, Rn, rows));   /* [rows]: the part within each row */
		if (rows > 1) a2 = ggml_cast(g, ggml_add(g, ggml_cast(g, a2, GGML_TYPE_F32), ggml_scale(g, ggml_arange(g, 0.0f, (float)rows, 1.0f), (float)Rn)), GGML_TYPE_I32);
		ggml_tensor *pos = get_rows(g, ggml_reshape_2d(g, at_, 1, Rn * rows), a2);   /* [1, rows] */
		if (rows == 1) return { ggml_cast(g, ggml_reshape_1d(g, pos, 1), GGML_TYPE_I32), pos };
		return { ggml_cast(g, ggml_sub(g, ggml_reshape_1d(g, pos, rows), base), GGML_TYPE_I32), pos };
	};
	ggml_tensor *a = amax(t).second;   /* [1, rows] */
	ggml_tensor *m = get_rows(g, ggml_reshape_2d(g, t, 1, n * rows), ggml_cast(g, ggml_reshape_1d(g, a, rows), GGML_TYPE_I32));   /* [1, rows]: x at it */
	/* (x == m) * (n - iota): x - m is 0 where x == m and negative elsewhere (m is the largest; x = m = ±inf gives NaN, and sgn(NaN) is 0: equal),
	 * so 1 + sgn(x - m) is 1 and 0. m and n - iota broadcast over the rows (round 84: their copies, and |.|, were 3 more passes over the logits) */
	ggml_tensor *rank = ggml_reshape_2d(g, ggml_scale_bias(g, ggml_arange(g, 0.0f, (float)n, 1.0f), -1.0f, (float)n), n, 1);   /* n - iota */
	ggml_tensor *sg = ggml_sgn(g, ggml_sub(g, t, ggml_reshape_2d(g, m, 1, rows)));
	ggml_tensor *score = ggml_add(g, ggml_mul(g, sg, rank), rank);
	int64_t ne[4];
	if (!ne_of(c, ne)) return false;
	/* a row with NaN: n, as the decomposition gives (max() is NaN there, and nothing equals it) */
	int64_t nr[4] = { 1, rows, 1, 1 };
	/* (NaN in the row: fewer than n of step(|x| + 1), each 1 where x is not NaN; the count is exact below 2^24) */
	ggml_tensor *has_nan = ggml_step(g, ggml_scale_bias(g, ggml_sum_rows(g, ggml_step(g, ggml_scale_bias(g, ggml_abs(g, t), 1.0f, 1.0f))), -1.0f, (float)n - 0.5f));
	ggml_tensor *nix = select(has_nan, filled(nr, (float)n), ggml_reshape_2d(g, ggml_cast(g, amax(score).first, GGML_TYPE_F32), 1, rows), nr);
	v[i] = { shaped(ggml_cast(g, nix, GGML_TYPE_I32), ne), SK_INT32 };
	return true;
}

/* where(c, fill, take(pool, slots, 0)), c = equal(x, k) per row ([B, 1, ...], through reshapes), fill and k scalars, x and the slots inputs read on the
 * host, the pool an input read by nothing else and written back by set_rows(pool, slots, ...): a recurrent state of a slot pool, zero for a sequence
 * that starts in its slot. The rows whose x equals k are filled in the pool before the run (SlotReset; the set_rows writes them anyway), and the where
 * is the take: no copy of the states per step (a select is a copy of both sides, of every row, every step) */
/* slot_reset's form, from the program alone (no translation: claims and check mode ask it too): step i is where(c, fill, take(pool, slots, 0)) as
 * slot_reset takes it. chain (or null): the steps the plugin computes as one there, the where, the take and c's reshapes and equal; x and k: the
 * equal's operands (the host input and the constant) */
static bool reset_form(const sk_program *p, uint32_t i, std::vector<int32_t> *chain, int32_t *x_out = nullptr, int32_t *k_out = nullptr)
{
	auto at = [&](int32_t k) -> const sk_step & { return p->steps[k]; };
	auto is = [&](int32_t k, int op) { return at(k).kind == SK_STEP_OP && at(k).op == op; };
	const sk_step &s = p->steps[i];
	if (!is((int32_t)i, SKOP_WHERE) || s.noperands != 3) return false;
	int32_t c = s.operands[0], fill = s.operands[1], tk = s.operands[2];
	if (!is(fill, SKOP_CONSTANT) || at(fill).ndim != 0 || !is(tk, SKOP_TAKE) || at(tk).iv[0] != 0) return false;
	int32_t pool = at(tk).operands[0], slots = at(tk).operands[1];
	const sk_step &ps = at(pool), &ss = at(slots);
	if (ps.kind != SK_STEP_INPUT || ss.ndim != 1 || !host_readable(p, slots) || ps.ndim < 1) return false;
	int64_t B = ss.dims[0];
	const sk_step &cs = at(c);
	if (cs.ndim < 1 || cs.dims[0] != B) return false;
	for (int d = 1; d < cs.ndim; d++) if (cs.dims[d] != 1) return false;
	std::vector<int32_t> ch{ (int32_t)i, tk };
	while (is(c, SKOP_RESHAPE)) { ch.push_back(c); c = at(c).operands[0]; }
	if (!is(c, SKOP_EQUAL)) return false;
	ch.push_back(c);
	int32_t x = at(c).operands[0], k = at(c).operands[1];
	if (is(x, SKOP_CONSTANT)) std::swap(x, k);
	if (!is(k, SKOP_CONSTANT) || at(k).ndim != 0 || !host_readable(p, x) || at(x).ndim != 1 || at(x).dims[0] != B || (at(x).dtype != SK_INT64 && at(x).dtype != SK_INT32)) return false;
	bool written = false;
	for (uint32_t j = i + 1; j < p->nsteps && !written; j++) if (is((int32_t)j, SKOP_SET_ROWS) && at(j).operands[0] == pool && at(j).operands[1] == slots) written = true;
	if (!written) return false;
	if (chain) *chain = ch;
	if (x_out) *x_out = x;
	if (k_out) *k_out = k;
	return true;
}

bool Tr::slot_reset(uint32_t i)
{
	const sk_step &s = p->steps[i];
	std::vector<int32_t> chain;
	int32_t x = -1, k = -1;
	if (!reset_form(p, i, &chain, &x, &k)) return false;
	/* (compiler 4, item 1+4) asked for its own steps (check mode): the where, the take and the condition are the plugin's, so that fusion leaves
	 * them (a generated kernel had taken them: the state then a kernel's result, no slot pool for the slot kernels, the flat token batch's
	 * convolution and gated delta rule ran as their decompositions on ggml-cuda) */
	if (check) { for (int32_t q : chain) own_step(q); return false; }
	const int32_t fill = s.operands[1], tk = s.operands[2], pool = p->steps[tk].operands[0], slots = p->steps[tk].operands[1];
	if (uses[tk] != 1 || !v[tk].t || uses[pool] != 2) return false;
	const sk_step &ps = p->steps[pool];
	auto at = [&](int32_t q) -> const sk_step & { return p->steps[q]; };
	ggml_tensor *leaf = nullptr;
	for (InSpec &q : pl->ins) if (q.step == pool) leaf = q.leaf;
	if (!leaf || (leaf->type != GGML_TYPE_F32 && leaf->type != GGML_TYPE_F16 && leaf->type != GGML_TYPE_BF16)) return false;
	SlotReset r; r.pool = leaf; r.slot_step = slots; r.x_step = x; r.k_scalar = at(k).index; r.k_dt = at(k).dtype; r.fill_scalar = at(fill).index; r.fill_dt = at(fill).dtype; r.S = ps.dims[0];
	pl->slot_resets.push_back(r);
	v[i] = { as_dt(v[tk].t, s.dtype), s.dtype };
	return true;
}

/* a mixture's router, softmax(logits) -> topk (values and indices) -> values / sum(values): llama.cpp's sequence of nodes (soft_max, reshape, argsort,
 * view, get_rows, reshape, sum_rows, clamp, div, reshape), expanded into the graph at once, which ggml-vulkan runs as one kernel (TOPK_MOE).
 * The clamp of the sum to 2^-14 is llama.cpp's; here it changes nothing: the k largest of E probabilities sum to at least k / E (>= 2^-14 is checked) */
bool Tr::moe_router(uint32_t i)
{
	const sk_step &t = p->steps[i];
	int32_t sm = t.operands[0];
	const sk_step &S = p->steps[sm];
	if (!gf || S.kind != SK_STEP_OP || S.op != SKOP_SOFTMAX || !v[sm].t || v[sm].t->op != GGML_OP_SOFT_MAX || v[sm].t->type != GGML_TYPE_F32) return false;
	ggml_tensor *probs = v[sm].t;
	int64_t E = probs->ne[0], T = ggml_nrows(probs), k = t.iv[0];
	if (T < 1 || !t.iv[2] || t.iv[1] != S.ndim - 1 || (double)k / (double)E < 6.103515625e-5) return false;
	int32_t vs = -1, is = -1, sum = -1, dv = -1;
	for (uint32_t j = 0; j < p->nsteps; j++) {
		const sk_step &q = p->steps[j];
		if (q.kind != SK_STEP_OP || q.noperands < 1 || q.operands[0] != sm || q.niv < 3 || q.iv[0] != k) continue;
		if (q.op == SKOP_TOPK_VALUES) vs = (int32_t)j;
		if (q.op == SKOP_TOPK_INDICES) is = (int32_t)j;
	}
	if (vs < 0 || is < 0) return false;
	for (uint32_t j = 0; j < p->nsteps; j++) {
		const sk_step &q = p->steps[j];
		if (q.kind != SK_STEP_OP) continue;
		if (q.op == SKOP_SUM && q.operands[0] == vs && !q.iv[1] && q.niv == 3 && (q.iv[2] == p->steps[vs].ndim - 1 || q.iv[2] == -1) && q.iv[0]) sum = (int32_t)j;
	}
	if (sum < 0) return false;
	for (uint32_t j = 0; j < p->nsteps; j++) {
		const sk_step &q = p->steps[j];
		if (q.kind == SK_STEP_OP && q.op == SKOP_DIV && q.operands[0] == vs && q.operands[1] == sum) dv = (int32_t)j;
	}
	if (dv < 0 || p->steps[vs].dtype != SK_FLOAT32 || p->steps[dv].dtype != SK_FLOAT32) return false;
	int64_t nev[4], nes[4], ned[4], nei[4];
	if (!ne_of(p->steps[vs], nev) || !ne_of(p->steps[sum], nes) || !ne_of(p->steps[dv], ned) || !ne_of(p->steps[is], nei)) return false;
	/* (rows of any rank: [E, T, B] in the batch form. Round 98: no node between a softmax of [E, T] and what reads it: ggml-cuda's fusion of the
	 * router (TOPK_MOE) wants soft_max, reshape, argsort, view, get_rows in a row; with the reshape it ran as ten kernels) */
	if (probs->ne[2] != 1 || probs->ne[3] != 1) probs = ggml_reshape_2d(g, probs, E, T);
	ggml_tensor *probs3 = ggml_reshape_3d(g, probs, 1, E, T);
	ggml_tensor *sel = ggml_argsort_top_k(g, probs, (int)k);                    /* [k, T] I32 (a view of the sort for T > 1) */
	ggml_tensor *w = ggml_reshape_2d(g, get_rows(g, probs3, sel), k, T);   /* [k, T] */
	ggml_tensor *ws = ggml_sum_rows(g, w);
	ggml_tensor *wd = ggml_div(g, w, ggml_clamp(g, ws, 6.103515625e-5f, INFINITY));
	ggml_tensor *w3 = ggml_reshape_3d(g, wd, 1, k, T);
	ggml_build_forward_expand(gf, w3);
	pre[vs] = { ggml_reshape_4d(g, w, nev[0], nev[1], nev[2], nev[3]), SK_FLOAT32 };
	pre[is] = { ggml_reshape_4d(g, cont(sel), nei[0], nei[1], nei[2], nei[3]), SK_INT32 };
	pre[sum] = { ggml_reshape_4d(g, ws, nes[0], nes[1], nes[2], nes[3]), SK_FLOAT32 };
	pre[dv] = { ggml_reshape_4d(g, w3, ned[0], ned[1], ned[2], ned[3]), SK_FLOAT32 };
	v[i] = pre[(int32_t)i];
	return true;
}

void Tr::join_products()
{
	pl->joined = 0;
	auto is_op = [&](int32_t k, int op) { return k >= 0 && p->steps[k].kind == SK_STEP_OP && p->steps[k].op == op; };
	/* the gate and up products of a GLU: left as they are */
	std::set<uint32_t> glu;
	for (uint32_t m = 0; m < p->nsteps; m++) {
		if (!is_op((int32_t)m, SKOP_MUL)) continue;
		const sk_step &mu = p->steps[m];
		for (int j = 0; j < 2; j++) {
			int32_t sl = mu.operands[j], other = mu.operands[1 - j];
			if (!(is_op(sl, SKOP_SILU) || is_op(sl, SKOP_GELU)) || uses[sl] != 1) continue;
			int32_t gate = p->steps[sl].operands[0];
			if (is_op(gate, SKOP_MATMUL) && is_op(other, SKOP_MATMUL) && p->steps[gate].operands[0] == p->steps[other].operands[0]) { glu.insert((uint32_t)gate); glu.insert((uint32_t)other); }
		}
	}
	struct Key { int32_t x; int stored; int type; int64_t K; int prec; bool operator<(const Key &o) const { return std::tie(x, stored, type, K, prec) < std::tie(o.x, o.stored, o.type, o.K, o.prec); } };
	std::map<Key, Join> by;
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step &s = p->steps[i];
		if (s.kind != SK_STEP_OP || s.op != SKOP_MATMUL || s.dtype != SK_FLOAT32 || glu.count(i)) continue;
		const sk_step &a = p->steps[s.operands[0]], &bs = p->steps[s.operands[1]];
		if (a.dtype != SK_FLOAT32 || a.ndim < 2 || !is_op(s.operands[1], SKOP_PERMUTE_DIMS) || bs.ndim != 2 || bs.iv[0] != 1 || bs.iv[1] != 0 || uses[s.operands[1]] != 1) continue;
		int32_t w = bs.operands[0], param = -1;
		const int prec = sk_step_precision(p, &s);
		ggml_type type = GGML_TYPE_COUNT;
		if (is_op(w, SKOP_CAST) && p->steps[w].dtype == SK_FLOAT32 && uses[w] == 1) {   /* (a narrow weight widened: as the product reads it) */
			int32_t q = p->steps[w].operands[0];
			int d = p->steps[q].dtype;
			if (p->steps[q].kind == SK_STEP_PARAM && uses[q] == 1 && (d == SK_FLOAT16 || d == SK_BFLOAT16)) {
				param = q;
				type = !cpu && prec <= (d == SK_FLOAT16 ? SK_PRECISION_HIGH : SK_PRECISION_MEDIUM) ? (d == SK_FLOAT16 ? GGML_TYPE_F16 : GGML_TYPE_BF16) : GGML_TYPE_F32;
			}
		} else if (p->steps[w].kind == SK_STEP_PARAM && p->steps[w].dtype == SK_FLOAT32 && uses[w] == 1) {
			param = w; type = GGML_TYPE_F32;
		}
		if (param < 0 || p->steps[param].ndim != 2 || p->steps[param].dims[1] != a.dims[a.ndim - 1]) continue;
		Join &J = by[{ s.operands[0], p->steps[param].dtype, (int)type, a.dims[a.ndim - 1], prec }];   /* (weights stored in one dtype, read in one) */
		J.type = type; J.K = a.dims[a.ndim - 1]; J.prec = prec;
		J.steps.push_back(i); J.params.push_back(param); J.off.push_back(J.N);
		J.N += p->steps[param].dims[0];
	}
	for (auto &kv : by) {
		if (kv.second.steps.size() < 2) continue;
		pl->joined += (int)kv.second.steps.size();
		for (uint32_t st : kv.second.steps) join_of[st] = joins.size();
		joins.push_back(kv.second);
	}
#ifdef SKEIN_GGML_CUDA_KERNELS
	if (cuda && pl->awq_kernel && q4k_mma_dev()) {
		struct NKey { int32_t x; int64_t K; bool z; bool operator<(const NKey &o) const { return std::tie(x, K, z) < std::tie(o.x, o.K, o.z); } };
		std::map<NKey, NbJoin> nby;
		auto own_param = [&](int32_t k) { return k >= 0 && p->steps[k].kind == SK_STEP_PARAM && uses[k] == 1; };
		for (uint32_t i = 0; i < p->nsteps; i++) {
			const sk_step &s = p->steps[i];
			if (s.kind != SK_STEP_OP || s.op != SKOP_MATMUL_NBITS || s.noperands < 3) continue;
			const int64_t N = attr_i(s, "N", 0), K = attr_i(s, "K", 0);
			if (N <= 0 || K <= 0 || K % 32 || attr_i(s, "block_size", 0) != 32 || p->steps[s.operands[2]].dtype != SK_FLOAT16) continue;
			bool ok = own_param(s.operands[1]) && own_param(s.operands[2]) && (s.noperands < 4 || own_param(s.operands[3]));
			const sk_step &xs = p->steps[s.operands[0]];
			const bool aq = !float_qmm && p->numerics == SK_NUMERICS_MIXED && xs.kind == SK_STEP_OP && xs.op == SKOP_CAST
				&& p->steps[xs.operands[0]].kind == SK_STEP_OP && p->steps[xs.operands[0]].op == SKOP_CAST && p->steps[xs.operands[0]].dtype == SK_Q8_1;
			if (!ok || (!aq && sk_step_precision(p, &s) >= SK_PRECISION_HIGHEST)) continue;
			NbJoin &J = nby[{ s.operands[0], K, s.noperands > 3 }];
			J.K = K; J.steps.push_back(i); J.off.push_back(J.N); J.N += N;
		}
		for (auto &kv : nby) {
			if (kv.second.steps.size() < 2) continue;
			pl->joined += (int)kv.second.steps.size();
			for (uint32_t st : kv.second.steps) nbjoin_of[st] = nbjoins.size();
			nbjoins.push_back(kv.second);
		}
		if (getenv("SKEIN_GGML_TRACE") && !check && !nbjoins.empty()) {
			std::map<std::string, int> c;
			for (const NbJoin &J : nbjoins) {
				std::string k = std::to_string(J.steps.size()) + " 4-bit AWQ products (K " + std::to_string(J.K) + ", rows";
				for (uint32_t st : J.steps) k += " " + std::to_string(attr_i(p->steps[st], "N", 0));
				c[k + ")"]++;
			}
			for (auto &e : c) fprintf(stderr, "joined %3d x %s\n", e.second, e.first.c_str());
		}
	}
#endif
	if (getenv("SKEIN_GGML_TRACE") && !check && !joins.empty()) {   /* stderr: the joins, by the number of products and their rows */
		std::map<std::string, int> c;
		for (const Join &J : joins) {
			std::string k = std::to_string(J.steps.size()) + " products (" + ggml_type_name(J.type) + ", K " + std::to_string(J.K) + ", rows";
			for (int32_t q : J.params) k += " " + std::to_string(p->steps[q].dims[0]);
			c[k + ")"]++;
		}
		for (auto &e : c) fprintf(stderr, "joined %3d x %s\n", e.second, e.first.c_str());
	}
}

bool Tr::step(uint32_t i)
{
	const sk_step &s = p->steps[i];
	int64_t ne[4];
	tl_translating_step = (int32_t)i;
	tl_translating_at = &s;

	if (s.kind == SK_STEP_INPUT && s.dim_names && getenv("SKEIN_GGML_TEST_REFUSE")) {   /* (a test hook: an input with a dimension named __refuse__ makes ggml assert here, as a program with shapes it refuses) */
		for (int d = 0; d < s.ndim; d++) if (s.dim_names[d] && !strcmp(s.dim_names[d], "__refuse__")) { ggml_tensor *t = ggml_new_tensor_1d(in, GGML_TYPE_F32, 4); ggml_reshape_1d(g, t, 5); }
	}
	if (s.kind == SK_STEP_INPUT) {
		if (!ne_of(s, ne)) return false;
		ggml_type t = gtype(s.dtype);   /* (a Float64 scalar input, AdamW's hyperparameters: held as Float32) */
		if (t == GGML_TYPE_COUNT || (held(s.dtype) == SK_INT32 && sk_dtype_bytes((sk_dtype)s.dtype, 8) < 8)) return no("an input of dtype %d", s.dtype);   /* (not the packed ones) */
		if (s.dtype == SK_FLOAT64 && s.ndim != 0 && !f64_ok((int32_t)i)) return no("a Float64 input that is not only cast to Float32 (Float64 values are held as Float32)");
		/* a cache that attention_kv keeps by positions ([1, MAX, Hk, D]): a leaf of rows [D * Hk, MAX], the shape set_rows writes into, as llama.cpp's cache
		 * is (with a reshape in between, ggml-vulkan's fused rope + set_rows sees the cache as a source of its own and does not fuse); the same bytes */
		bool rows2d = false;
		for (uint32_t j = i + 1; j < p->nsteps && !rows2d; j++) {
			const sk_step &q = p->steps[j];
			if (q.kind == SK_STEP_OP && q.op == SKOP_ATTENTION_KV && (q.operands[3] == (int32_t)i || q.operands[4] == (int32_t)i) && attr_i(q, "cache_layout", 0) == 1 && s.ndim == 4 && s.dims[0] == 1) rows2d = true;
		}
		/* no memory of its own until a run uploads one (run_plan()): an input that comes as a ggml tensor on the device is used where it is
		 * (a slot pool, a training step's weights from the step before), and on a device in host memory a host input is read where it is.
		 * ggml-vulkan reads the buffer of every tensor of a graph */
		ggml_context *ic = ne[0] * ne[1] * ne[2] * ne[3] == 0 ? in : lin;   /* (one of no elements: a tensor of the plan's own, which costs nothing; it is never uploaded) */
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* (compiler 4) narrow integers and Bool on ggml-cuda: the input's bytes uploaded as they are, widened on the device (VIS_WIDEN) to the
		 * dtype ggml holds. Widened on the host, an image's or a packed board's bytes were 4 times the bytes over the bus, and the host's
		 * conversion before it (the chess step's UInt8 boards: 2.0 ms of a step at 64 rows, 8.5 at 256) */
		const int wk = s.dtype == SK_UINT8 ? VIS_SRC_U8 : s.dtype == SK_INT8 ? VIS_SRC_I8 : s.dtype == SK_UINT16 ? VIS_SRC_U16 : s.dtype == SK_INT16 ? VIS_SRC_I16 : s.dtype == SK_BOOL ? VIS_SRC_BOOL : -1;
		if (cuda && wk >= 0 && !rows2d && ic == lin) {
			/* (an input that comes as a device tensor of ours is held widened already: bound to the second leaf, and copied as it is, VisOp::copy) */
			const int64_t n = ne[0] * ne[1] * ne[2] * ne[3];
			ggml_tensor *leaf = ggml_new_tensor_1d(ic, GGML_TYPE_I8, (int64_t)sk_dtype_bytes((sk_dtype)s.dtype, (uint64_t)n));
			ggml_tensor *wide = ggml_new_tensor_4d(ic, t, ne[0], ne[1], ne[2], ne[3]);
			ggml_set_input(leaf);
			ggml_set_input(wide);
			VisOp op;
			op.kind = VIS_WIDEN; op.N = n; op.C = wk;
			pl->vis_ops.push_back(op);
			pl->own_ops = true;
			InSpec is; is.step = (int32_t)i; is.index = s.index; is.leaf = leaf; is.dt = s.dtype; is.raw = true; is.wide = wide; is.wop = &pl->vis_ops.back();
			pl->ins.push_back(is);
			ggml_tensor *a2[2] = { leaf, wide };
			v[i] = { ggml_custom_4d(g, t, ne[0], ne[1], ne[2], ne[3], a2, 2, own_op_cpu, 1, &pl->vis_ops.back()), s.dtype == SK_BOOL ? SK_BOOL : held(s.dtype) };
			pl->widened_inputs++;
			return true;
		}
#endif
		ggml_tensor *leaf = rows2d ? ggml_new_tensor_2d(ic, t, ne[0] * ne[1], ne[2]) : ggml_new_tensor_4d(ic, t, ne[0], ne[1], ne[2], ne[3]);
		ggml_set_input(leaf);
		InSpec is; is.step = (int32_t)i; is.index = s.index; is.leaf = leaf; is.dt = s.dtype;
		pl->ins.push_back(is);
		v[i] = { rows2d ? ggml_reshape_4d(g, leaf, ne[0], ne[1], ne[2], ne[3]) : leaf, s.dtype == SK_BOOL ? SK_BOOL : held(s.dtype) };
		return true;
	}
	if (s.kind == SK_STEP_PARAM) {
		if (!ne_of(s, ne)) return false;
		ggml_type t = gtype(s.dtype);
		/* a dtype ggml does not hold as it is (Int64, Bool, the narrow and packed integers, Float64, Float8): converted when a step reads it (converted());
		 * an operation that reads its host bytes (matmul_nbits) takes it as it is */
		if (t == GGML_TYPE_COUNT || held(s.dtype) != s.dtype) { v[i] = { nullptr, s.dtype }; return true; }
		ggml_tensor *wt = ggml_new_tensor_4d(w, t, ne[0], ne[1], ne[2], ne[3]);
		pl->wparams.emplace_back(s.index, wt);
		if (!check && p->params && p->params[s.index]) {   /* (keyed by its memory: the same captured tensor in another plan) */
			const DLManagedTensorVersioned *pt = p->params[s.index];
			char key[96]; snprintf(key, sizeof key, "p:%p:%llu", (const void *)((const uint8_t *)pt->dl_tensor.data + pt->dl_tensor.byte_offset), (unsigned long long)ggml_nbytes(wt));
			pl->wkey[wt] = std::to_string(pl->dev) + "|" + key + "|" + std::to_string((int)wt->type);
		}
		if (t == GGML_TYPE_F16 || t == GGML_TYPE_BF16) param_of[wt] = (int32_t)i;
		v[i] = { wt, s.dtype };
		return true;
	}
	if (s.op == SKOP_CONSTANT) {
		ggml_tensor *leaf = ggml_new_tensor_1d(in, GGML_TYPE_F32, 1);
		ggml_set_input(leaf);
		pl->scalars.emplace_back(s.index, leaf);
		v[i] = { leaf, s.dtype < 0 ? SK_FLOAT32 : s.dtype };   /* (Bool and integers: their value in Float32, exact below 2^24) */
		if (s.dtype >= 0 && !is_floatish(s.dtype) && s.dtype != SK_BOOL && held(s.dtype) != SK_INT32 && !(s.dtype == SK_FLOAT64 && f64_ok((int32_t)i))) return no("a scalar of dtype %d", s.dtype);
		return true;
	}
	{ auto pit = pre.find((int32_t)i); if (pit != pre.end()) { v[i] = pit->second; return true; } }
	if (s.kind == SK_STEP_OP && s.ndim >= 0 && s.ndim <= SK_MAX_NDIM) {
		/* what it makes, by its size: a value larger than any device holds is not made (ggml's sizes overflow and its contexts fail to allocate:
		 * it aborts the process); one of no elements is zeros of its shape (ggml's kernels of empty operands divide by zero or abort) */
		bool known = true, over = false;
		int64_t n = 1;
		for (int a = 0; a < s.ndim; a++) { if (s.dims[a] < 0) known = false; else if (__builtin_mul_overflow(n, s.dims[a], &n)) over = true; }
		if (known && (over || n > ((int64_t)1 << 40))) return no("a value of more than 2^40 elements (more than any device holds)");
		if ((s.op == SKOP_TAKE || s.op == SKOP_SCATTER_ADD || s.op == SKOP_SCATTER_MAX || s.op == SKOP_SCATTER_MIN) && s.noperands >= 2 && s.niv >= 1) {   /* (indices into an axis of 0: every one out of range, as the
			                                                                                       * reference says; a division by 0 in take(), round 56) */
			const sk_step &x = p->steps[s.operands[0]], &ix = p->steps[s.operands[1]];
			int64_t ni = 1;
			for (int a = 0; a < ix.ndim; a++) ni *= ix.dims[a] < 0 ? 1 : ix.dims[a];
			if (s.iv[0] >= 0 && s.iv[0] < x.ndim && x.dims[s.iv[0]] == 0 && ni > 0) return no("%s: indices into an axis of 0 (every one is out of range)", s.op_name);
		}
		int hd = s.dtype == SK_BOOL ? SK_BOOL : held(s.dtype);
		if (known && n == 0 && s.dtype >= 0 && gtype(hd == SK_BOOL ? SK_FLOAT32 : hd) != GGML_TYPE_COUNT && ne_of(s, ne)) { v[i] = { as_dt(filled(ne, 0.0f), hd), hd }; return true; }
	}
#ifdef SKEIN_GGML_CUDA_KERNELS
	if (!mt_skip.empty() && mt_skip[i]) { v[i] = { nullptr, s.dtype }; return true; }   /* (a step of a sum of squares sumsq() computes at its root) */
	if (!mt_roots.empty()) { auto it = mt_roots.find((int32_t)i); if (it != mt_roots.end()) return sumsq(i, it->second); }
#endif
	if (s.op == SKOP_CAST && !is_floatish(s.dtype) && argmax(i)) { argmax_n[(int32_t)i] = argmax_last_n; return true; }
	if (s.op == SKOP_CAST && p->steps[s.operands[0]].kind == SK_STEP_OP && p->steps[s.operands[0]].op == SKOP_BITWISE_RIGHT_SHIFT) {   /* random numbers (philox_as_floats) */
		const sk_step &sh = p->steps[s.operands[0]], &ph = p->steps[sh.operands[0]];
		if (ph.kind == SK_STEP_OP && ph.op == SKOP_PHILOX) {
			int32_t k = sh.operands[1];
			while (p->steps[k].op == SKOP_CAST) k = p->steps[k].operands[0];
			ggml_tensor *seed = v[ph.operands[0]].t, *off = v[ph.operands[1]].t, *by = v[k].t;
			int64_t ne[4];
			if (!seed || !off || !by || !ne_of(s, ne)) return no("random numbers: the seed, the offset or the shift is not a value here");
			ggml_tensor *args[3] = { seed, off, by };
			pl->own_ops = true;
			v[i] = { as_dt(ggml_custom_4d(g, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3], args, 3, own_op_cpu, 1, &philox_own), s.dtype), s.dtype };
			return true;
		}
	}
	if (s.op != SKOP_MATMUL_NBITS && s.op != SKOP_RESULT)
		for (uint32_t j = 0; j < s.noperands; j++) {
			int32_t o = s.operands[j];
			if (v[o].t) continue;
			if (!lazy[o].empty()) return no("%s", lazy[o].c_str());
			if (p->steps[o].kind == SK_STEP_PARAM && !SK_DTYPE_IS_QUANT(p->steps[o].dtype)) {   /* a weight converted on the host: by a cast, to its dtype (the cast exactly) */
				if (s.op == SKOP_CAST && (is_floatish(s.dtype) || held(s.dtype) == SK_INT32 || s.dtype == SK_BOOL)) { v[i] = converted(o, s.dtype); return v[i].t != nullptr; }
				if (p->steps[o].dtype == SK_FLOAT64) return no("Float64 arithmetic (Float64 values are held as Float32)");
				if (!(v[o] = converted(o, p->steps[o].dtype)).t) return false;
				continue;
			}
			return no("%s of a weight of dtype %d", s.op_name, p->steps[o].dtype);
		}
	if (s.op == SKOP_EXTERNAL && s.name && !strcmp(s.name, "skein.tp_collective")) return tp_collective(i, s);
	if (SKOP_IS_NAMED(s.op)) return named(i, s);
	if (s.op == SKOP_EXTERNAL && s.name && !strcmp(s.name, "skein.kernel")) return gen_kernel(i, s);
	if (s.op == SKOP_RESULT) {
		const std::vector<Val> &r = res[s.operands[0]];
		if ((size_t)s.iv[0] >= r.size() || !r[s.iv[0]].t) return no("%s", lazy[s.operands[0]].empty() ? "a result that is not made" : lazy[s.operands[0]].c_str());
		v[i] = r[s.iv[0]];
		return true;
	}
	if (!ne_of(s, ne)) return false;
	if (!five_ok(s)) return no("%s of a value of more than 4 dimensions (ggml has 4; held as 4, the outermost merged, only where they are not told apart)", s.op_name);
	auto O = [&](uint32_t j) -> Val & { return v[s.operands[j]]; };
	int nd = s.ndim, dt = s.dtype;
	ggml_tensor *r = nullptr;
	/* (more than 4 dimensions: an operand that does not tile the merged axes, broadcast first; its own value back after the step) */
	std::vector<std::pair<int32_t, ggml_tensor *>> unbcast;
	struct Restore { std::vector<Val> &v; std::vector<std::pair<int32_t, ggml_tensor *>> &u; ~Restore() { for (auto &e : u) v[e.first].t = e.second; } } restore_{ v, unbcast };
	bool elementwise = false;
	if (s.kind == SK_STEP_OP) switch (s.op) {
	case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_DIV: case SKOP_POW: case SKOP_MAXIMUM: case SKOP_LESS: case SKOP_EQUAL: case SKOP_FLOOR_DIVIDE:
	case SKOP_REMAINDER: case SKOP_FMOD: case SKOP_WHERE: elementwise = true; break;
	default: break;
	}
	if (nd > 4 && elementwise)
		for (uint32_t j = 0; j < s.noperands; j++) {
			const sk_step &x = p->steps[s.operands[j]];
			bool whole = x.ndim == nd;
			for (int a = 0; a < nd && whole; a++) whole = x.dims[a] == s.dims[a];
			int64_t xn = 1;
			for (int a = 0; a < x.ndim; a++) xn *= x.dims[a];
			if (whole || xn == 1) continue;
			bool seen = false;
			for (auto &e : unbcast) seen = seen || e.first == s.operands[j];
			if (seen || !O(j).t) continue;
			ggml_tensor *b = bcast_nd(O(j).t, s.operands[j], s, ne);
			unbcast.push_back({ s.operands[j], O(j).t });
			O(j).t = b;
		}
	if (dt >= 0 && !is_floatish(dt) && dt != SK_BOOL && !(held(dt) == SK_INT32 && sk_dtype_bytes((sk_dtype)dt, 8) >= 8) && !(s.op == SKOP_TAKE && SK_DTYPE_IS_QUANT(dt)) && !(s.op == SKOP_CAST && dt == SK_Q8_1)
		&& !(dt == SK_FLOAT64 && ((s.op == SKOP_CAST && is_floatish(O(0).dt)) || f64_ok((int32_t)i)))) return no("%s of dtype %s", s.op_name, sk_dtype_name((sk_dtype)dt));   /* (the dtype by name: widen round 15) */
	/* integers are computed in Float32 (round 73): an operation that reads or makes integers in Float32 runs here only where libskein's static
	 * analysis (sk_step.has_range: shapes, literal values, dtype bounds) proves every integer it reads and makes within 2^24 in magnitude, where
	 * Float32 holds them exactly; elsewhere (an Int64 input's arithmetic, a product past 2^24) the placement runs it on another device */
	if (s.kind == SK_STEP_OP && !exact_ints((int32_t)i)) return no("%s of integers not proven within 2^24 (ggml computes integers in Float32)", s.op_name);
	if (s.kind == SK_STEP_OP && ne[0] * ne[1] * ne[2] * ne[3] > 0) {   /* (0.1.0-beta2) an operand of no elements, a result of some: ggml's kernels divide by the
		                                                               * operand's rows (SIGFPE on ggml-cpu); the result made without them, or declined */
		int empty = -1;
		for (uint32_t j = 0; j < s.noperands && empty < 0; j++) {
			const sk_step &x = p->steps[s.operands[j]];
			int64_t n = 1;
			for (int a = 0; a < x.ndim; a++) n *= x.dims[a];
			if (x.ndim > 0 && n == 0) empty = (int)j;
		}
		if (empty >= 0) {
			switch (s.op) {
			case SKOP_CONCAT: break;   /* (its empty parts add nothing: as any concat) */
			case SKOP_PAD: r = as_dt(filled(ne, (float)s.fv), dt); break;   /* (all padding) */
			case SKOP_SUM: case SKOP_MATMUL: r = as_dt(filled(ne, 0.0f), dt); break;   /* (sums of nothing) */
			case SKOP_PROD: r = as_dt(filled(ne, 1.0f), dt); break;
			case SKOP_SCATTER_ADD: case SKOP_SCATTER_MAX: case SKOP_SCATTER_MIN: case SKOP_UPDATE_SLICE:   /* (no updates: the operand as it is) */
				if (empty == 0) return no("%s of an operand of no elements", s.op_name);
				r = as_dt(f32(cont(O(0).t)), dt);
				break;
			default: return no("%s of an operand of no elements (ggml's kernels divide by its rows)", s.op_name);
			}
			if (r) goto made;
		}
	}
	switch (s.op) {
	case SKOP_RESHAPE: case SKOP_CONTIGUOUS: {
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* x [N, C, H, W] with each value repeated k times along H and W, as reshape(broadcast_to(reshape(x, [N, C, H, 1, W, 1]), [N, C, H, k, W, k]),
		 * [N, C, H k, W k]) read by nothing else (nearest upsampling by an integer): one kernel (vision.cu), not two repeats */
		if (s.op == SKOP_RESHAPE && cuda && pl->vis_up && s.ndim == 4 && is_floatish(s.dtype) && s.dtype != SK_FLOAT64) {
			const sk_step &bc = p->steps[s.operands[0]];
			const sk_step *rs = bc.kind == SK_STEP_OP && bc.op == SKOP_BROADCAST_TO && bc.ndim == 6 && uses[s.operands[0]] == 1 ? &p->steps[bc.operands[0]] : nullptr;
			if (rs && rs->kind == SK_STEP_OP && rs->op == SKOP_RESHAPE && rs->ndim == 6 && uses[bc.operands[0]] == 1) {
				const sk_step &xs = p->steps[rs->operands[0]];
				const int64_t k = bc.dims[3];
				ggml_tensor *xt = v[rs->operands[0]].t;
				if (xt && xs.ndim == 4 && k >= 1 && bc.dims[5] == k && rs->dims[3] == 1 && rs->dims[5] == 1 && xs.dims[0] > 0 && xs.dims[1] > 0 && xs.dims[2] > 0 && xs.dims[3] > 0
					&& rs->dims[0] == xs.dims[0] && rs->dims[1] == xs.dims[1] && rs->dims[2] == xs.dims[2] && rs->dims[4] == xs.dims[3]
					&& bc.dims[0] == xs.dims[0] && bc.dims[1] == xs.dims[1] && bc.dims[2] == xs.dims[2] && bc.dims[4] == xs.dims[3]
					&& s.dims[0] == xs.dims[0] && s.dims[1] == xs.dims[1] && s.dims[2] == xs.dims[2] * k && s.dims[3] == xs.dims[3] * k) {
					VisOp op;
					op.kind = VIS_UPSAMPLE; op.N = xs.dims[0]; op.C = xs.dims[1]; op.H = xs.dims[2]; op.W = xs.dims[3]; op.scale = k;
					ggml_tensor *args[1] = { f32(cont(xt)) };   /* (before the push: f32() of a BFloat16 value pushes its own conversion, and back() was that) */
					pl->vis_ops.push_back(op);
					pl->own_ops = true;
					dt = v[rs->operands[0]].dt;
					r = as_dt(ggml_custom_4d(g, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3], args, 1, own_op_cpu, 1, &pl->vis_ops.back()), dt);
					break;
				}
			}
		}
#endif
		ggml_tensor *x0 = O(0).t;
		bool same = x0->ne[0] == ne[0] && x0->ne[1] == ne[1] && x0->ne[2] == ne[2] && x0->ne[3] == ne[3];
		r = same && uses[s.operands[0]] == 1 && x0->op == GGML_OP_ADD ? x0 : shaped(x0, ne);   /* (a sum of adds reshaped to its own shape, read only here: no
		                                                                                          * node, so the residual add that follows joins ggml's MULTI_ADD) */
		dt = O(0).dt;
		break;
	}
	case SKOP_PERMUTE_DIMS:
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* the permute of the plugin's attention [B, H, T, D], read by nothing else, back to [B, T, H, D] (a model's join of its heads): the kernel
		 * writes that layout; no copy */
		if (nd == 4 && s.niv >= 4 && s.iv[0] == 0 && s.iv[1] == 2 && s.iv[2] == 1 && s.iv[3] == 3 && uses[s.operands[0]] == 1 && O(0).t && (O(0).dt == SK_FLOAT32 || O(0).dt == SK_BFLOAT16)) {
			ggml_tensor *at = O(0).t, *vinv = nullptr;   /* (compiler 4) vinv: the attention of a scaled v, scaled back by a factor per sample */
			if (at->op == GGML_OP_MUL && own_op(at->src[0]) && at->src[1]->ne[0] == 1 && at->src[1]->ne[1] == 1 && at->src[1]->ne[2] == 1) { vinv = at->src[1]; at = at->src[0]; }
			if (!own_op(at)) at = nullptr;
			if (at)
			for (VisOp &ao : pl->vis_ops) if ((const void *)&ao == custom_params(at).userdata && ao.kind == VIS_ATTENTION && !ao.out_rows_first) {
				VisOp op = ao;
				op.out_rows_first = true;
				pl->vis_ops.push_back(op);
				ggml_tensor *args[4] = { at->src[0], at->src[1], at->src[2], op.attn_lse ? at->src[3] : nullptr };
				r = ggml_custom_4d(g, at->type, at->ne[0], at->ne[2], at->ne[1], at->ne[3], args, op.attn_lse ? 4 : 3, own_op_cpu, 1, &pl->vis_ops.back());   /* (autocast: BFloat16 where the kernel writes it so) */
				if (op.attn_lse) for (auto &fw : pl->attn_fw) if (fw.second.o == at) { fw.second.o = r; fw.second.rows_first = true; }   /* (its gradient reads this o, [B, T, H, D]) */
				if (vinv) r = ggml_mul(g, r, vinv);
				break;
			}
			if (r) { dt = O(0).dt; break; }
		}
		/* (compiler 4) the permute of a batch of products (own_matmul()'s), read by nothing else, whose permuted layout cuBLAS can write: the
		 * rows of each product one stride apart, the products another (a model's join of its heads after an attention written out, the
		 * gradients' of its heads into the linears'). The product writes that layout; no copy (one a head merge: 84 of the chess model's
		 * step at 12 heads, 5.2 ms) */
		if (nd <= 4 && uses[s.operands[0]] == 1 && O(0).t && (O(0).dt == SK_FLOAT32 || O(0).dt == SK_BFLOAT16)) {
			ggml_tensor *m = O(0).t;
			while (m->op == GGML_OP_RESHAPE && m->src[0] && ggml_are_same_shape(m, m->src[0])) m = m->src[0];
			VisOp *mo = own_kernel(m);
			if (mo && mo->kind == VIS_MATMUL && mo->mm_batch > 1 && !mo->mm_ldc && ggml_are_same_shape(m, O(0).t) && ggml_is_contiguous(m)) {
				int ax[4] = { 0, 1, 2, 3 };
				for (int a = 0; a < nd; a++) ax[nd - 1 - s.iv[a]] = nd - 1 - a;
				int64_t rne[4], cs[4];   /* (the result's dims, and its dense strides in elements) */
				for (int j = 0; j < 4; j++) rne[ax[j]] = m->ne[j];
				cs[0] = 1;
				for (int k = 1; k < 4; k++) cs[k] = cs[k - 1] * rne[k - 1];
				const int64_t s1 = cs[ax[1]], s2 = cs[ax[2]], s3 = cs[ax[3]];
				if (ax[0] == 0 && (m->ne[2] == 1 || m->ne[3] == 1 || s3 == s2 * m->ne[2]) && s1 <= INT32_MAX) {
					VisOp op = *mo;
					op.mm_ldc = s1; op.mm_sc = m->ne[2] > 1 ? s2 : s3;
					pl->vis_ops.push_back(op);
					ggml_tensor *args[2] = { m->src[0], m->src[1] };
					r = ggml_custom_4d(g, m->type, rne[0], rne[1], rne[2], rne[3], args, 2, own_op_cpu, 1, &pl->vis_ops.back());
					if (!check) pl->matmul_permuted++;
					dt = O(0).dt;
					break;
				}
			}
		}
#endif
		r = permute(*this, O(0).t, nd, s.iv, p->steps[s.operands[0]].dims); dt = O(0).dt; break;
	case SKOP_BROADCAST_TO:   /* (more than 4 dimensions: each run of axes repeated in its place, not the merged axis tiled) */
		r = nd > 4 ? bcast_nd(f32(O(0).t), s.operands[0], s, ne) : rep(f32(O(0).t), shape_tmpl(ne)); dt = O(0).dt; r = as_dt(r, dt); break;
	case SKOP_SLICE: {
		const sk_step &x = p->steps[s.operands[0]];
		if (nd > 4) {   /* (more than 4 dimensions: one axis at a time, the tensor as [before, the axis, after]; a view, or get_rows for a negative step) */
			ggml_tensor *t = cont(O(0).t);
			std::vector<int64_t> cur(x.dims, x.dims + nd);
			for (int a = 0; a < nd && (uint32_t)a < s.niv / 4; a++) {
				int64_t start = s.iv[4 * a], step = s.iv[4 * a + 2], flags = s.iv[4 * a + 3], dim = cur[(size_t)a], L = s.dims[a];
				if (flags & 0xffff00) return no("a slice of more than 4 dimensions with a dynamic bound");
				if (L == dim && step == 1) continue;
				if (L == 0) return no("an empty slice of more than 4 dimensions");
				if (step > 0) { if (flags & 1) start = 0; if (start < 0) start += dim; start = std::max<int64_t>(0, std::min(start, dim)); }
				else { if (flags & 1) start = dim - 1; if (start < 0) start += dim; start = std::min(start, dim - 1); }
				int64_t before = 1, after = 1;
				for (int q = 0; q < a; q++) before *= cur[(size_t)q];
				for (int q = a + 1; q < nd; q++) after *= cur[(size_t)q];
				ggml_tensor *t3 = ggml_reshape_3d(g, cont(t), after, dim, before);
				if (step > 0) t = ggml_cont(g, ggml_view_3d(g, t3, after, L, before, t3->nb[1] * (size_t)step, t3->nb[2], (size_t)start * t3->nb[1]));
				else {
					int64_t nek[4];
					ggml_tensor *idx = ggml_cast(g, ggml_scale_bias(g, ggml_arange(g, 0.0f, (float)L, 1.0f), (float)step, (float)start), GGML_TYPE_I32);
					t = as_dt(outer_back(get_rows(g, outer(f32(t3), 1, nek), idx), 1, nek), O(0).dt);
				}
				cur[(size_t)a] = L;
			}
			r = as_dt(shaped(cont(t), ne), O(0).dt);
			dt = O(0).dt;
			break;
		}
		int dyn = -1;
		for (uint32_t a = 0; a < s.niv / 4; a++) if (s.iv[4 * a + 3] & 0xff00) { if (dyn >= 0) return no("a slice with dynamic starts on two axes"); dyn = (int)a; }
		if (dyn >= 0) {   /* a dynamic start (and a stop the length after it): the rows start .. start + n - 1 of that axis, by get_rows; the other axes whole */
			for (uint32_t a = 0; a < s.niv / 4; a++) if ((int)a != dyn && s.dims[a] != x.dims[a]) return no("a slice with a dynamic start and another axis cut");
			if (s.iv[4 * dyn + 2] != 1) return no("a slice with a dynamic start and a step");
			int k = nd - 1 - dyn;
			int64_t nek[4];
			ggml_tensor *m = outer(f32(O(0).t), k, nek);
			r = outer_back(get_rows(g, m, run_of(O((uint32_t)(s.iv[4 * dyn + 3] >> 8 & 0xff)).t, s.dims[dyn], x.dims[dyn], true, "slice")), k, nek);
			r = as_dt(r, O(0).dt);
			dt = O(0).dt;
			break;
		}
		/* (ternary round 10) a view of the source as it is (its elements adjacent), not of a contiguous copy of it: the slices of a joined product's
		 * rows (the attention's q and its gate, of the 27B's 8-row step) were a copy node of the whole first. A negative step: of the copy */
		bool neg = false;
		for (uint32_t a = 0; a < s.niv / 4; a++) neg |= s.iv[4 * a + 2] < 0 && !(s.iv[4 * a + 3] & 0xffff00);
		ggml_tensor *src = !neg && O(0).t->nb[0] == ggml_type_size(O(0).t->type) && ggml_blck_size(O(0).t->type) == 1 ? O(0).t : cont(O(0).t);
		std::vector<bool> taken(s.niv / 4, false);
		for (uint32_t a = 0; a < s.niv / 4; a++) {   /* a negative step: the rows start, start + step, ... of that axis by get_rows (then whole there) */
			int64_t start = s.iv[4 * a], step = s.iv[4 * a + 2], flags = s.iv[4 * a + 3], dim = x.dims[a];
			if (step >= 0 || (flags & 0xffff00)) continue;
			if (nd > 4) return no("a slice with a negative step of 5 dimensions");
			if (flags & 1) start = dim - 1;
			if (start < 0) start += dim;
			if (start > dim - 1) start = dim - 1;
			if (s.dims[a] == 0 || start < 0) return no("an empty slice with a negative step");
			int k = nd - 1 - (int)a;
			int64_t nek[4];
			ggml_tensor *idx = ggml_cast(g, ggml_scale_bias(g, ggml_arange(g, 0.0f, (float)s.dims[a], 1.0f), (float)step, (float)start), GGML_TYPE_I32);
			src = outer_back(get_rows(g, outer(f32(src), k, nek), idx), k, nek);
			if (O(0).dt != SK_FLOAT32) src = as_dt(src, O(0).dt);
			taken[a] = true;
		}
		size_t off = 0, nb[4] = { src->nb[0], src->nb[1], src->nb[2], src->nb[3] };
		for (uint32_t a = 0; a < s.niv / 4; a++) {
			int64_t start = s.iv[4 * a], step = s.iv[4 * a + 2], flags = s.iv[4 * a + 3], dim = x.dims[a];
			if (taken[a]) continue;
			if (flags & 0xffff00) return no("a slice with a dynamic bound");
			if (step <= 0) return no("a slice with a step of %lld", (long long)step);
			if (flags & 1) start = 0;
			if (start < 0) start += dim;
			if (start < 0) start = 0;
			if (start > dim) start = dim;
			int k = nd - 1 - (int)a;
			off += (size_t)start * src->nb[k];
			nb[k] = src->nb[k] * (size_t)step;
		}
		if (nb[0] != src->nb[0]) {   /* a step along the innermost axis (a view's elements are adjacent): the span viewed, then every step-th by get_rows */
			int64_t st = (int64_t)(nb[0] / src->nb[0]), span = (ne[0] - 1) * st + 1, nek[4];
			ggml_tensor *w_ = ggml_cont(g, ggml_view_4d(g, src, span, ne[1], ne[2], ne[3], nb[1], nb[2], nb[3], off));
			ggml_tensor *m = outer(f32(w_), 0, nek);
			ggml_tensor *idx = ggml_cast(g, ggml_scale(g, ggml_arange(g, 0.0f, (float)ne[0], 1.0f), (float)st), GGML_TYPE_I32);
			v[i] = { as_dt(outer_back(get_rows(g, m, idx), 0, nek), O(0).dt), O(0).dt };
			return true;
		}
		r = ggml_view_4d(g, src, ne[0], ne[1], ne[2], ne[3], nb[1], nb[2], nb[3], off);   /* a view: its readers copy it where they need it contiguous */
		v[i] = { r, O(0).dt };
		return true;
	}
	case SKOP_CONCAT: {
		int k = nd - 1 - (int)s.iv[0];
		bool same = true;   /* operands of the result's type: concatenated as they are (no casts) */
		for (uint32_t j = 0; j < s.noperands; j++) same = same && O(j).t->type == gtype(dt) && (dt == SK_FLOAT16 || dt == SK_FLOAT32);
		/* (compiler 4, autocast) parts of a BFloat16 step held in Float32 (an attention gradient's dq, dk and dv: its kernel writes Float32 sums), all
		 * alike: their view too, held in Float32 as they are */
		bool wide = dt == SK_BFLOAT16 && s.noperands > 1;
		for (uint32_t j = 0; j < s.noperands && wide; j++) wide = O(j).t->type == GGML_TYPE_F32;
		bool narrow = dt == SK_BFLOAT16 && s.noperands > 1;   /* (or stored as BFloat16: io16 16) */
		for (uint32_t j = 0; j < s.noperands && narrow; j++) narrow = O(j).t->type == GGML_TYPE_BF16;
		if ((same || wide || narrow) && s.noperands > 1 && ne_of(s, ne)) {   /* (compiler 4) parts that lie side by side in one value (adjacent views of it, as an attention
		                                                  * gradient's dq, dk and dv packed: out_packed): the view of the whole, no copy. A part copied to be
		                                                  * reshaped (a model's join of the heads) is taken as the view of the bytes it copied (restrided()) */
			std::vector<ggml_tensor *> parts(s.noperands);
			for (uint32_t j = 0; j < s.noperands; j++) parts[j] = restrided(O(j).t);
			ggml_tensor *b0 = parts[0];
			bool adj = b0 && b0->view_src != nullptr;
			size_t next = adj ? b0->view_offs : 0;
			for (uint32_t j = 0; j < s.noperands && adj; j++) {
				ggml_tensor *t = parts[j];
				if (!t) { adj = false; break; }
				adj = t->view_src == b0->view_src && t->view_offs == next && t->type == b0->type;
				for (int a2 = 0; a2 < 4 && adj; a2++) adj = t->nb[a2] == b0->nb[a2] && (a2 == k || t->ne[a2] == ne[a2]);
				next += (size_t)t->ne[k] * t->nb[k];
			}
			if (adj) {
				r = ggml_view_4d(g, b0->view_src, ne[0], ne[1], ne[2], ne[3], b0->nb[1], b0->nb[2], b0->nb[3], b0->view_offs);
				own_step((int32_t)i);   /* (no work, a view: not a generated kernel's, which copied each part contiguous first and wrote the concat. The
				                         * chess step with the clip: 36 copies of attention gradients, 2.4 ms) */
				break;
			}
		}
		bool tile = s.noperands > 1;   /* one operand again and again: its tiles, one REPEAT. Round 84: a linear attention's q and k heads repeated for its
		                                * value heads were 2 concats each, and ggml-cuda runs a concat of a batch one kernel per row (1,536 a decode step
		                                * of the 27B at 8 sequences, 3.7 ms) */
		for (uint32_t j = 1; j < s.noperands; j++) tile = tile && s.operands[j] == s.operands[0];
		if (tile && same && ne_of(s, ne)) {
			r = runs(ggml_repeat(g, unit_stride(O(0).t), shape_tmpl(ne)));
			if (r) r = as_dt(r, dt);
			if (r) break;
		}
		if (s.noperands > 2 && (dt == SK_FLOAT32 || dt == SK_FLOAT16 || dt == SK_BFLOAT16) && ne_of(s, ne)) {
			/* (widen round 5) many parts: the first padded to the result's size, the others set into it in place, each part copied once (a chain
			 * of concats of two copies the first parts again with each: a stack of 30 layers' gradients was 15 times its size). (widen round 9)
			 * Float16 and BFloat16 too, in Float32 (ggml pads and sets Float32) and rounded back, exact: a BFloat16 step's stacked gradients
			 * took the chain, 270 concat nodes in SmolLM2's step */
			ggml_tensor *p0 = f32(cont(O(0).t));
			int pad[4] = { 0, 0, 0, 0 };
			pad[k] = (int)(ne[k] - p0->ne[k]);
			r = runs(ggml_pad(g, p0, pad[0], pad[1], pad[2], pad[3]));
			size_t off = r ? (size_t)p0->ne[k] * r->nb[k] : 0;
			for (uint32_t j = 1; j < s.noperands && r; j++) {
				ggml_tensor *pj = f32(cont(O(j).t));
				r = runs(ggml_set_inplace(g, r, pj, r->nb[1], r->nb[2], r->nb[3], off));
				off += (size_t)pj->ne[k] * (r ? r->nb[k] : 0);
			}
			if (r && !wide) r = as_dt(r, dt);   /* (wide: parts of a BFloat16 step held in Float32, held so as the view of adjacent ones is: the same bits) */
			if (r) break;
		}
		if (same) {
			r = O(0).t;
			for (uint32_t j = 1; j < s.noperands && r; j++) r = runs(ggml_concat(g, r, O(j).t, k));
			if (r) break;
		}
		r = f32(O(0).t);
		for (uint32_t j = 1; j < s.noperands; j++) r = ggml_concat(g, r, f32(O(j).t), k);
		if (!wide) r = as_dt(r, dt);   /* (wide, as above: the parts' Float32 as it is. Two parts came here and were rounded to BFloat16, where the
		                                * view of adjacent ones was not: tests/ggml/attention_qkv_slices.phpt, "not the bits of the copies' run") */
		break;
	}
	case SKOP_CAST:
#ifdef SKEIN_GGML_CUDA_KERNELS
		if ((r = epilogue_narrow(i))) break;
#endif
		if (dt == SK_Q8_1) {   /* quantize_row_q8_1 held as ggml's Q8_0, by the device's quantiser (the same d; a q may differ by one where x / d is
		                        * within a Float32 ulp of a half-integer: ggml rounds x * (127 / amax) half to even, see NOTES; s is d * sum(q), which a
		                        * product of its dequantisation needs no more): a product reads it dequantised (below), or ggml's integer products
		                        * requantise it to exactly these q and d */
			if (!is_floatish(O(0).dt) || O(0).t->ne[0] % 32) return no("cast to Q8_1 of dtype %d", O(0).dt);
			v[i] = { ggml_cast(g, f32(cont(O(0).t)), GGML_TYPE_Q8_0), SK_Q8_1 };
			return true;
		}
		if (dt == SK_BOOL) { r = ggml_scale_bias(g, eq0(f32(O(0).t)), -1.0f, 1.0f); break; }   /* x != 0 (NaN too) */
		if (held(dt) == SK_INT32) {   /* (held as I32; ggml's conversion to I32 truncates, as the cast does) */
			int bits = dt == SK_INT4 || dt == SK_UINT4 ? 4 : dt == SK_INT2 || dt == SK_UINT2 ? 2 : (int)sk_dtype_bytes((sk_dtype)dt, 1) * 8;   /* (packed: their own width, not the byte that holds one) */
			bool from_int = held(O(0).dt) == SK_INT32;
			if (bits >= 32 && from_int) { v[i] = { O(0).t, SK_INT32 }; return true; }
			ggml_tensor *x = f32(cont(O(0).t));
			if (!from_int && O(0).dt != SK_BOOL) {   /* (NaN and infinities: 0, as the reference converts them; ggml's conversion gives INT_MIN, round 56) */
				int64_t xne[4] = { x->ne[0], x->ne[1], x->ne[2], x->ne[3] };
				x = select(ggml_add(g, nan01(x), ggml_step(g, ggml_scale_bias(g, ggml_abs(g, x), 1.0f, -FLT_MAX))), filled(xne, 0.0f), x, xne);
			}
			if (O(0).dt == SK_BOOL) { r = as_dt(x, dt); break; }   /* (0 or 1: as it is; no temporaries for Any()/All() over every gradient) */
			if (!from_int) x = ggml_trunc(g, x);
			if (bits > 32 || dt == SK_UINT32) {   /* (held as I32: a value outside its range cannot be held; an error after the run, as for an input) */
				int64_t xne[4] = { x->ne[0], x->ne[1], x->ne[2], x->ne[3] };
				ggml_tensor *hi = ggml_step(g, ggml_scale_bias(g, x, 1.0f / 2147483648.0f, -1.0f + 1.0f / 16777216.0f));   /* x >= 2^31 */
				ggml_tensor *low = dt == SK_INT64 ? ggml_step(g, ggml_scale_bias(g, x, -1.0f / 2147483648.0f, -1.0f)) : ggml_step(g, ggml_scale(g, x, -1.0f));   /* x < -2^31 (unsigned: x < 0) */
				bad.push_back({ ggml_sum(g, ggml_add(g, hi, low)), std::string("cast(): a value does not fit ") + sk_dtype_name((sk_dtype)dt) + " as ggml holds it (32 bits)", true });
				r = as_dt(select(ggml_add(g, hi, low), filled(xne, 0.0f), x, xne), dt);
				break;
			}
			/* wrapped modulo 2^bits (PHP's (int) and then the dtype's width), exactly in Float32: m = x - M floor(x / M) in [0, M) (for 8 and 16 bits exact for
			 * every x: an integer below 2^24, a multiple of M's divisors above), and for a signed dtype m - M where m >= M / 2 */
			float M = bits == 32 ? 4294967296.0f : (float)(1 << bits);
			ggml_tensor *m = ggml_sub(g, x, ggml_scale(g, ggml_floor(g, ggml_scale(g, x, 1.0f / M)), M));
			if (dt == SK_INT8 || dt == SK_INT16 || dt == SK_INT32 || dt == SK_INT4 || dt == SK_INT2) m = ggml_sub(g, m, ggml_scale(g, ggml_floor(g, ggml_scale(g, m, 2.0f / M)), M));
			if (bits == 32) {   /* (x - 2^32 floor(x / 2^32) is exact only where |x| >= 2^31, x a multiple of 256 there: inside the range x is the value) */
				int64_t xne[4] = { x->ne[0], x->ne[1], x->ne[2], x->ne[3] };
				m = select(ggml_step(g, ggml_scale_bias(g, ggml_abs(g, x), 1.0f / 2147483648.0f, -1.0f + 1.0f / 16777216.0f)), m, x, xne);
			}
			r = as_dt(m, dt);
			break;
		}
		if (O(0).dt == SK_BOOL) { r = as_dt(f32(O(0).t), dt); break; }
		/* (compiler 4) a value its producer wrote in the dtype cast to (a BFloat16 product's Float32 sums, to_f32): as it is */
		if (dt == SK_FLOAT32 && O(0).dt == SK_BFLOAT16 && O(0).t->type == GGML_TYPE_F32) { v[i] = { O(0).t, dt }; return true; }
		if (dt == SK_BFLOAT16 && O(0).dt == SK_FLOAT32 && O(0).t->type == GGML_TYPE_BF16) { v[i] = { O(0).t, dt }; return true; }   /* (and the converse: a softmax whose readers are this cast and its gradient) */
		if (dt == SK_FLOAT64 || O(0).dt == SK_FLOAT64) { r = as_dt(f32(O(0).t), held(dt)); break; }   /* (Float64 held as Float32 where that is exact: f64_ok) */
		if (held(O(0).dt) == SK_INT32 && O(0).t->type == GGML_TYPE_F32 && is_floatish(dt)) { r = as_dt(O(0).t, dt); break; }   /* (an integer scalar, held in Float32) */   /* (ggml's conversion to I32 truncates, as the cast does) */
		if (!is_floatish(dt) || !(is_floatish(O(0).dt) || O(0).t->type == GGML_TYPE_I32 || (O(0).t->type >= GGML_TYPE_Q4_0 && O(0).t->type < GGML_TYPE_COUNT)))
			return no("cast from %d to %d", O(0).dt, dt);
		if (ggml_is_quantized(O(0).t->type)) {   /* a dequantisation: only as the weight of a product (below), whose operand it is */
			v[i] = O(0);
			v[i].dt = dt;
			return true;
		}
		if (dt == SK_FLOAT32 && O(0).t->type == GGML_TYPE_F16) {   /* a widening: the Float16 value as it is (exact in Float32); a reader that needs Float32
		                                                            * converts on load or makes the one copy f32() keeps for every reader */
			v[i] = { O(0).t, dt };
			return true;
		}
		/* (compiler round 7) a BFloat16 weight widened to Float32: once, when the plan is made (f32(): a weight of the plan, shared by the
		 * plans of the same weights), not a copy every run. A norm's gain is such a cast: a decode step of Qwen3-0.6B launched 111 of them,
		 * one for each norm, and a measurement of a norm's kernel against its operations counted one for the operations. Weights of at
		 * most 2^18 elements (1 MB in Float32): a larger one stays a copy of the run, in the graph's memory, not a second weight on the
		 * device for as long as the plan lives. Where the weight is not known when the plan is made (one a run writes), f32() is the
		 * copy as before. SKEIN_GGML_NO_WEIGHT_CAST_ONCE=1: the copy every run
		 * Only of a weight (a captured parameter, or a reshape of one): f32() of a value the graph computes is another thing (it is kept per
		 * tensor, and a padded value has its parts set into it afterwards: concat_many_narrow.phpt and cross_entropy_kernel.phpt differed) */
		if (dt == SK_FLOAT32 && O(0).t->type == GGML_TYPE_BF16 && ggml_nelements(O(0).t) <= ((int64_t)1 << 18) && !no_weight_cast_once
			&& (param_of.count(O(0).t) || (O(0).t->view_src && param_of.count(O(0).t->view_src)))) { r = f32(O(0).t); break; }
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* (compiler 4, autocast) a Float32 value cast to BFloat16 on ggml-cuda: the plugin's conversion (vectorised; fuse_bf16_casts() lets the node that
		 * passes over the value write it), not ggml's element copy */
		if (dt == SK_BFLOAT16 || dt == SK_FLOAT32) if (ggml_tensor *o = own_convert(O(0).t, gtype(dt))) { r = o; break; }
#endif
		r = as_dt(O(0).t, dt);
		break;
	case SKOP_MUL:   /* the chosen experts' outputs [k, 1, hid] (a reshape of ggml_mul_mat_id's [hid, k, 1]) times their weights [k, 1, 1]: the product on
	                 * mul_mat_id's own result, which ggml-vulkan fuses into it (MUL_MAT_ID_MUL); the result read as ours through a reshape */
		for (int j = 0; j < 2; j++) {
			ggml_tensor *e = O(j).t, *w_ = O(1 - j).t;
			if (!e || !w_ || e->op != GGML_OP_RESHAPE || e->src[0]->op != GGML_OP_MUL_MAT_ID || e->src[0]->type != GGML_TYPE_F32 || w_->type != GGML_TYPE_F32) continue;
			ggml_tensor *mm = e->src[0];
			if (ggml_nelements(w_) != mm->ne[1] || mm->ne[2] != 1 || dt != SK_FLOAT32) continue;
			/* the weights as a [1, k] tensor already in the graph where the chain of reshapes has one (the router's), else a reshape (a node between the
			 * product and the mul: no fusion) */
			ggml_tensor *w3 = nullptr;
			for (ggml_tensor *c = w_; c; c = c->op == GGML_OP_RESHAPE ? c->src[0] : nullptr)
				if (c->ne[0] == 1 && c->ne[1] == mm->ne[1] && c->ne[2] == 1 && c->ne[3] == 1 && ggml_is_contiguous(c)) w3 = c;
			if (!w3) w3 = ggml_reshape_3d(g, cont(w_), 1, mm->ne[1], 1);
			ggml_tensor *m = ggml_mul(g, mm, w3);
			if (gf) ggml_build_forward_expand(gf, m);   /* (right after the product: ggml fuses them, MUL_MAT_ID_MUL) */
			r = shaped(m, ne);
			break;
		}
		if (r) break;
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* GEGLU of one product of many rows, f = x @ W^T + b read by nothing but its halves, f[..., :D] * gelu(f[..., D:]): one own node
		 * (vision.cu: the product into scratch memory, one pass makes the result; the 2 D values a row never enter the graph's memory) */
		if (cuda && pl->vis_linear && dt == SK_FLOAT32) for (int j = 0; j < 2 && !r; j++) {
			const int32_t gk0 = s.operands[j], ak = s.operands[1 - j];
			const sk_step &gs = p->steps[gk0], &as = p->steps[ak];
			if (gs.kind != SK_STEP_OP || gs.op != SKOP_GELU || attr_i(gs, "approximate", 0) || uses[gk0] != 1) continue;
			const int32_t gk = gs.operands[0];
			const sk_step &g2 = p->steps[gk];
			if (g2.kind != SK_STEP_OP || g2.op != SKOP_SLICE || as.kind != SK_STEP_OP || as.op != SKOP_SLICE || g2.operands[0] != as.operands[0] || uses[gk] != 1 || uses[ak] != 1) continue;
			const int32_t fk = as.operands[0];
			const sk_step &f = p->steps[fk];
			if (uses[fk] != 2 || f.kind != SK_STEP_OP || f.op != SKOP_ADD || f.ndim < 1 || f.dtype != SK_FLOAT32 || f.dims[f.ndim - 1] < 2 || f.dims[f.ndim - 1] % 2) continue;
			const int fn = f.ndim;
			const int64_t D = f.dims[fn - 1] / 2;
			auto half = [&](const sk_step &sl, int64_t from) {   /* f's last axis from `from`, D values, step 1; the other axes whole */
				if (sl.ndim != fn || sl.dims[fn - 1] != D || sl.niv < (uint32_t)(4 * fn)) return false;
				for (int a = 0; a < fn; a++) {
					if (sl.iv[4 * a + 2] != 1 || (sl.iv[4 * a + 3] & 0xffff00) || (a + 1 < fn && sl.dims[a] != f.dims[a])) return false;
				}
				int64_t st = (sl.iv[4 * (fn - 1) + 3] & 1) ? 0 : sl.iv[4 * (fn - 1)];
				if (st < 0) st += 2 * D;
				return st == from;
			};
			if (!half(as, 0) || !half(g2, D)) continue;
			for (int q = 0; q < 2 && !r; q++) {
				const int32_t mk = f.operands[q], bk = f.operands[1 - q];
				const sk_step &bst = p->steps[bk];
				ggml_tensor *lin = v[mk].t, *bt = v[bk].t;
				while (lin && lin->op == GGML_OP_RESHAPE) lin = lin->src[0];
				if (!lin || !bt || !own_op(lin) || uses[mk] != 1 || bst.ndim != 1 || bst.dims[0] != 2 * D || !is_floatish(bst.dtype)) continue;
				for (VisOp &lo : pl->vis_ops) if ((const void *)&lo == custom_params(lin).userdata && lo.kind == VIS_LINEAR && lo.O == 2 * D) {
					VisOp op;
					op.kind = VIS_GEGLU; op.N = lo.N; op.C = lo.C; op.O = lo.O; op.wtype = lo.wtype; op.bias = true; op.sums16 = lo.sums16;
					ggml_tensor *args[3] = { lin->src[0], lin->src[1], f32(cont(bt)) };   /* (before the push, as erf's) */
					pl->vis_ops.push_back(op);
					r = shaped(ggml_custom_4d(g, GGML_TYPE_F32, D, lo.N, 1, 1, args, 3, own_op_cpu, 1, &pl->vis_ops.back()), ne);
					break;
				}
			}
		}
		if (r) break;
#endif
		/* silu(a) * b, the silu read by nothing else: one kernel (ggml's GLU), in the dtype of the product (the decomposition
	                 * rounds silu(a) to it first: within silu's contract) */
		for (int j = 0; j < 2; j++) {   /* (and gelu(a) * b: ggml's GEGLU, with gelu's own kernel arithmetic; not on the CPU, whose tanh gelu reads a Float16 table) */
			const sk_step &sl = p->steps[s.operands[j]];
			bool gl = sl.kind == SK_STEP_OP && sl.op == SKOP_GELU && (!cpu || !attr_i(sl, "approximate", 0));
			if (sl.kind != SK_STEP_OP || (sl.op != SKOP_SILU && !gl) || uses[s.operands[j]] != 1) continue;
			ggml_tensor *a = v[sl.operands[0]].t, *b = O(1 - j).t;
			if (!a || !b || !ggml_are_same_shape(a, b) || (dt != SK_FLOAT16 && dt != SK_FLOAT32)) break;
			/* (widen round 6) in Float16 the GLU keeps silu(a) unrounded: a fused kernel's contract, not the decomposition's exact steps (prefer
			 * 'accuracy'). Taken there, a Float16 training step gave other losses with activation checkpointing than without: the checkpointed
			 * layer reads its silu once (the GLU), the other keeps it for the backward pass (rounded, two kernels) */
			if (dt == SK_FLOAT16 && p->fused_kernels <= 0) break;
			auto glu = [&](ggml_tensor *x, ggml_tensor *y) {
				return sl.op == SKOP_SILU ? ggml_swiglu_split(g, x, y) : attr_i(sl, "approximate", 0) ? ggml_geglu_split(g, x, y) : ggml_geglu_erf_split(g, x, y);
			};
			if (a->op == GGML_OP_RESHAPE && b->op == GGML_OP_RESHAPE && a->src[0]->op == GGML_OP_MUL_MAT_ID && b->src[0]->op == GGML_OP_MUL_MAT_ID
				&& ggml_are_same_shape(a->src[0], b->src[0]) && a->type == gtype(dt) && b->type == gtype(dt)) {   /* the experts' gate and up products: the GLU on
				                                                                                                * their own results, which ggml-cuda fuses into them */
				if ((r = runs(glu(a->src[0], b->src[0])))) { r = shaped(r, ne); own_step((int32_t)i); own_step(s.operands[j]); break; }
			}
			/* (compiler 4) the GLU inside the products' kernel (ggml-cuda's, of one row; the experts' above): its steps this backend's own, kept
			 * from fusion (sk_backend.own_steps; it was a rule of kernel.cpp's for every GLU of two products) */
			if (a->op == GGML_OP_MUL_MAT && b->op == GGML_OP_MUL_MAT && a->src[1] == b->src[1] && a->ne[1] == 1 && cuda) { own_step((int32_t)i); own_step(s.operands[j]); }
			if (a->op == GGML_OP_MUL_MAT && b->op == GGML_OP_MUL_MAT && a->src[1] == b->src[1] && a->ne[1] == 1 && !check) {
				/* (round 83) the gate and up products of one row: ggml-cuda runs them with their GLU as one kernel, unless the GLU's result lies
				 * in memory that held the products' activation (a fused kernel may not write what it reads). Where ggml's allocator put the
				 * result there (after the join of other products changed the layout: 24 of q08's MLPs), the three kernels ran: the
				 * activation kept for the whole graph (a row) */
				ggml_tensor *x = a->src[1];
				ggml_set_output(x->view_src ? x->view_src : x);
			}
			/* (ternary round 10) rows apart in memory read as they are (ggml-cuda's and ggml-cpu's GLU take each operand's row stride): the
			 * joined products' gate and up of several rows (views of their rows of the one product) were copied first, a copy node each (two a
			 * layer of the 27B's 8-row step, 4.2 us between its product and the GLU). Each operand seen as [n, rows] where it is that */
			if (a->type == gtype(dt) && b->type == gtype(dt) && (cuda || cpu) && (!ggml_is_contiguous(a) || !ggml_is_contiguous(b))) {
				ggml_tensor *a2 = as_rows(a), *b2 = as_rows(b);
				if (a2 && b2 && a2->ne[0] != b2->ne[0]) { const int64_t n = std::min(a2->ne[0], b2->ne[0]); a2 = as_rows(a, n); b2 = as_rows(b, n); }
				if (a2 && b2 && a2->ne[0] == b2->ne[0] && a2->ne[1] == b2->ne[1] && (r = runs(glu(a2, b2)))) { r = ggml_reshape_4d(g, r, a->ne[0], a->ne[1], a->ne[2], a->ne[3]); break; }
			}
			if (a->type == gtype(dt) && b->type == gtype(dt)) r = runs(glu(cont(a), cont(b)));
			if (!r) r = as_dt(glu(f32(cont(a)), f32(cont(b))), dt);
			break;
		}
		if (r) break;
		/* fall through */
	case SKOP_ADD: case SKOP_SUB: case SKOP_DIV:
		/* integers (positions, token ids) in Float32: exact below 2^24 in magnitude; ggml has no integer arithmetic on the GPUs */
		if (!is_floatish(dt) && s.op == SKOP_DIV) return no("integer division");
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (s.op == SKOP_ADD && (r = epilogue_add(i, ne))) break;
		if (s.op == SKOP_MUL && (r = epilogue_scale(i, ne))) break;
		if (s.op == SKOP_ADD && (r = bf16_epilogue_add(i, ne))) break;
#endif
		r = as_dt(binop(s.op, O(0).t, O(1).t, ne, dt), dt);
		if (gf && s.op == SKOP_ADD && r->op == GGML_OP_ADD && (early.count(O(0).t) || early.count(O(1).t))) {   /* (an add of an early sum: right after it, ggml adds them in one kernel) */
			ggml_build_forward_expand(gf, r);
			early.insert(r);
		}
		break;
	case SKOP_FLOOR_DIVIDE: case SKOP_REMAINDER: case SKOP_FMOD: {   /* q = floor(a / b), corrected so that a - q b has b's sign (and for integers |a - q b| < |b|: the
	                                                   * quotient rounded in Float32); the remainder a - q b. Integers in Float32 (exact below 2^24), x / 0 and
	                                                   * x % 0 of integers 0 (the reference's); of floats as NumPy's (inf, NaN) */
		ggml_tensor *a = full_f32(O(0).t, ne), *b = full_f32(O(1).t, ne);
		ggml_tensor *q = ggml_floor(g, ggml_div(g, a, b));
		ggml_tensor *rb = ggml_mul(g, ggml_sub(g, a, ggml_mul(g, q, b)), b);
		q = ggml_sub(g, q, ggml_step(g, ggml_neg(g, rb)));
		bool ints = !is_floatish(dt);
		if (ints) {
			q = ggml_add(g, q, ggml_step(g, ggml_scale_bias(g, ggml_sub(g, rb, ggml_sqr(g, b)), 1.0f, 0.5f)));
			q = select(eq0(b), filled(ne, 0.0f), q, ne);
		}
		r = s.op == SKOP_FLOOR_DIVIDE ? q : ggml_sub(g, a, ggml_mul(g, q, b));
		if (s.op == SKOP_FMOD && ints) r = ggml_sub(g, r, ggml_mul(g, ggml_step(g, ggml_neg(g, ggml_mul(g, r, a))), b));   /* (fmod: the dividend's sign; r - b where r and a differ) */
		if (s.op == SKOP_FMOD && !ints) {
			/* (compiler 4) of floats: fmod(|a|, |b|) with a's sign, |a| - floor(|a| / |b|) |b| (+ |b| where rounding |a| / |b| took the
			 * quotient past). From the floored remainder, r - b where a and b differ cancelled: fmod(-0.0199, 3) was 3 - 0.0199 - 3, wrong in
			 * its last 17 bits (tests/ggml/fmod_floats.phpt); a |a| < |b| is a itself now, as C's fmod */
			ggml_tensor *aa = ggml_abs(g, a), *ab = ggml_abs(g, b);
			ggml_tensor *rm = ggml_sub(g, aa, ggml_mul(g, ggml_floor(g, ggml_div(g, aa, ab)), ab));   /* fmod(|a|, |b|) */
			rm = ggml_add(g, rm, ggml_mul(g, ggml_step(g, ggml_neg(g, rm)), ab));
			r = select(eq0(a), a, ggml_mul(g, rm, ggml_sgn(g, a)), ne);   /* (a's sign; a zero a itself: -0 stays -0) */
		}
		if (ints && s.op == SKOP_FMOD && (!check || pl->step_ws)) bad.push_back({ ggml_sum(g, eq0(b)), SK_MSG_MODULO_BY_ZERO, true });   /* (an error after the run, ext-buffers' rule) */
		if (ints && s.op != SKOP_FLOOR_DIVIDE) r = select(eq0(b), filled(ne, 0.0f), r, ne);
		if (!ints) {   /* (NumPy's divmod where an operand is infinite: x // ±inf is 0, or -1 where the signs differ, and x % ±inf x, or b where they
		                * differ; ±inf // b and ±inf % b NaN, but for b = 0 (a / 0 as above). NaN stays NaN: 0 x) */
			ggml_tensor *ib = ggml_step(g, ggml_scale_bias(g, ggml_abs(g, b), 1.0f, -FLT_MAX)), *ia = ggml_step(g, ggml_scale_bias(g, ggml_abs(g, a), 1.0f, -FLT_MAX));
			ggml_tensor *differ = ggml_step(g, ggml_neg(g, ggml_mul(g, a, b)));   /* (a b < 0; 0 where a is 0 or NaN) */
			ggml_tensor *at_inf = s.op == SKOP_FLOOR_DIVIDE ? ggml_add(g, ggml_neg(g, differ), ggml_scale(g, a, 0.0f)) : s.op == SKOP_FMOD ? a : select(differ, b, a, ne);   /* (fmod(x, ±inf): x) */
			r = select(ib, at_inf, r, ne);
			r = select(ggml_mul(g, ia, ggml_scale_bias(g, eq0(b), -1.0f, 1.0f)), filled(ne, NAN), r, ne);
		}
		r = as_dt(r, dt);
		break;
	}
	case SKOP_PROD: {   /* the reduced axes innermost, then the rows halved by products of their two halves (log2 n products; the order of a tree) */
		const sk_step &x = p->steps[s.operands[0]];
		bool red[SK_MAX_NDIM] = {};
		int xn = x.ndim;
		if (s.iv[1]) for (int a = 0; a < xn; a++) red[a] = true;
		else for (uint32_t k = 2; k < s.niv; k++) red[s.iv[k]] = true;
		int64_t axes[SK_MAX_NDIM] = { 0, 1, 2, 3 }; int na = 0;
		int64_t kept = 1, n = 1;
		for (int a = 0; a < xn; a++) if (!red[a]) axes[na++] = a;
		for (int a = 0; a < xn; a++) if (red[a]) axes[na++] = a;
		for (int a = 0; a < xn; a++) { if (red[a]) n *= x.dims[a]; else kept *= x.dims[a]; }
		ggml_tensor *t = ggml_reshape_2d(g, cont(permute(*this, f32(O(0).t), xn, axes, x.dims)), n, kept);
		if (n == 0) { int64_t one[4] = { 1, kept, 1, 1 }; t = ggml_reshape_2d(g, filled(one, 1.0f), 1, kept); }
		ggml_tensor *odd = nullptr;
		while (t->ne[0] > 1) {
			int64_t m = t->ne[0], h = m / 2;
			size_t es = ggml_element_size(t);
			if (m % 2) { ggml_tensor *l = ggml_cont(g, ggml_view_2d(g, t, 1, kept, t->nb[1], (size_t)(m - 1) * es)); odd = odd ? ggml_mul(g, odd, l) : l; }
			t = ggml_mul(g, ggml_cont(g, ggml_view_2d(g, t, h, kept, t->nb[1], 0)), ggml_cont(g, ggml_view_2d(g, t, h, kept, t->nb[1], (size_t)h * es)));
		}
		if (odd) t = ggml_mul(g, t, odd);
		r = as_dt(shaped(cont(t), ne), dt);
		break;
	}
	case SKOP_FLIP: {   /* per axis, its rows in reverse order (get_rows of the matrix [rest, M] of that axis) */
		r = f32(O(0).t);
		if (nd > 4) {   /* (more than 4 dimensions: per axis, the tensor as [before, the axis, after]) */
			for (uint32_t k = 0; k < s.niv; k++) {
				int64_t a = s.iv[k] < 0 ? s.iv[k] + nd : s.iv[k];
				if (a < 0 || a >= nd) return no("flip() of an axis out of range");
				if (s.dims[a] <= 1) continue;
				int64_t before = 1, after = 1, nek[4];
				for (int q = 0; q < a; q++) before *= s.dims[q];
				for (int q = (int)a + 1; q < nd; q++) after *= s.dims[q];
				ggml_tensor *idx = ggml_cast(g, ggml_scale_bias(g, ggml_arange(g, 0.0f, (float)s.dims[a], 1.0f), -1.0f, (float)(s.dims[a] - 1)), GGML_TYPE_I32);
				r = outer_back(get_rows(g, outer(ggml_reshape_3d(g, cont(r), after, s.dims[a], before), 1, nek), idx), 1, nek);
			}
			r = as_dt(shaped(cont(r), ne), dt);
			break;
		}
		for (uint32_t k = 0; k < s.niv; k++) {
			int64_t a = s.iv[k] < 0 ? s.iv[k] + nd : s.iv[k];
			if (a < 0 || a >= nd) return no("flip() of an axis out of range");
			if (s.dims[a] <= 1) continue;
			int kk = nd - 1 - (int)a;
			int64_t nek[4];
			ggml_tensor *idx = ggml_cast(g, ggml_scale_bias(g, ggml_arange(g, 0.0f, (float)s.dims[a], 1.0f), -1.0f, (float)(s.dims[a] - 1)), GGML_TYPE_I32);
			r = outer_back(get_rows(g, outer(r, kk, nek), idx), kk, nek);
		}
		r = as_dt(shaped(cont(r), ne), dt);
		break;
	}
	case SKOP_ARANGE: {   /* start + i * step: integers in Float32 (exact below 2^24); floats made on the host (start + i * step in Float64 rounded once, as the
		                   * reference defines it; ggml's Float32 arithmetic would round twice) */
		if (s.iv[4] == 0 && !s.iv[5]) { r = as_dt(filled(ne, 0.0f), dt); break; }   /* (no elements) */
		if (s.iv[4] < 1) return no("an arange with dynamic bounds");   /* (specialised: bounds that were operands are known, iv[0..2] hold them) */
		if (s.iv[3]) {
			if (s.iv[5]) return no("a floating-point arange with dynamic bounds");
			double d0, d2;
			memcpy(&d0, &s.iv[0], 8);
			memcpy(&d2, &s.iv[2], 8);
			const int64_t n = s.iv[4];
			const int to = held(dt);
			int64_t wne[4] = { n, 1, 1, 1 };
			r = host_weight(gtype(to), wne, [d0, d2, n, to](uint8_t *out) {
				std::vector<double> vals((size_t)n);
				for (int64_t k = 0; k < n; k++) vals[(size_t)k] = d0 + (double)k * d2;
				sk_convert(SK_FLOAT64, vals.data(), 1, (sk_dtype)to, out, 1, n);
			});
			break;
		}
		r = ggml_scale_bias(g, ggml_arange(g, 0.0f, (float)s.iv[4], 1.0f), (float)s.iv[2], (float)s.iv[0]);
		r = as_dt(r, dt);
		break;
	}
	case SKOP_NEG: r = un(dt, O(0).t, [&](ggml_tensor *x) { return ggml_neg(g, x); }); break;
	case SKOP_EXP: r = un(dt, O(0).t, [&](ggml_tensor *x) { return ggml_exp(g, x); }); break;
	case SKOP_LOG: r = un(dt, O(0).t, [&](ggml_tensor *x) { return ggml_log(g, x); }); break;
	case SKOP_SQRT: r = un(dt, O(0).t, [&](ggml_tensor *x) { return ggml_sqrt(g, x); }); break;
	case SKOP_SIN: case SKOP_COS:   /* (ggml-metal's sin and cos of infinities and NaN are 0, round 56: NaN there) */
		r = un(dt, O(0).t, [&](ggml_tensor *x) {
			ggml_tensor *y = s.op == SKOP_SIN ? ggml_sin(g, x) : ggml_cos(g, x);
			if (!metal) return y;
			x = cont(x);
			int64_t xn[4] = { x->ne[0], x->ne[1], x->ne[2], x->ne[3] };
			return select(ggml_add(g, nan01(x), ggml_step(g, ggml_scale_bias(g, ggml_abs(g, x), 1.0f, -FLT_MAX))), qnan(), cont(y), xn);
		});
		break;
	case SKOP_TANH: r = un(dt, O(0).t, [&](ggml_tensor *x) { return tanh_of(x); }); break;
	case SKOP_SIGMOID: r = un(dt, O(0).t, [&](ggml_tensor *x) { return ggml_sigmoid(g, x); }); break;
	case SKOP_ERF: {   /* ggml has no erf: Abramowitz and Stegun 7.1.26, sign(x) (1 - poly(t) exp(-x^2)), t = 1 / (1 + 0.3275911 |x|): |error| <= 1.5e-7 */
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* (widen round 12) ggml-cuda: one kernel of the plugin's (CUDA's erff). The polynomial was about ten passes over x and two full-size
		 * constants: in ViT-B/16's training step (GELU's gradient) 24 GB of writes, about 40 ms of its 265. SKEIN_GGML_NO_OWN_ERF=1: the polynomial */
		const bool no_own_erf = getenv("SKEIN_GGML_NO_OWN_ERF") != nullptr;
		if (cuda && !no_own_erf) {
			VisOp op;
			op.kind = VIS_ERF; op.N = ggml_nelements(O(0).t);
			/* (compiler 4) the operand before the push: f32() of a BFloat16 operand pushes its own conversion (own_convert(), VIS_TO_F32), and
			 * vis_ops.back() was that one: the node ran the conversion of Float32 bytes as if BFloat16 (diffops: erf of a BFloat16 [5, 7], -1.84 for 0.96) */
			ggml_tensor *args[1] = { cont(f32(O(0).t)) };
			pl->vis_ops.push_back(op);
			pl->own_ops = true;
			r = as_dt(ggml_custom_4d(g, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3], args, 1, own_op_cpu, 1, &pl->vis_ops.back()), dt);
			break;
		}
#endif
		r = as_dt(erf_poly(cont(f32(O(0).t)), ne), dt);
		break;
	}
	case SKOP_RECIPROCAL: {
		ggml_tensor *x = f32(O(0).t);
		r = as_dt(ggml_div(g, rep(ggml_arange(g, 1.0f, 2.0f, 1.0f), x), x), dt);
		break;
	}
	case SKOP_MAXIMUM: {   /* the two forms the decompositions write: max(x, 0) and max(x, -x) */
		const sk_step &b = p->steps[s.operands[1]];
		if (b.kind == SK_STEP_OP && b.op == SKOP_NEG && b.operands[0] == s.operands[0]) { r = as_dt(ggml_abs(g, f32(O(0).t)), dt); break; }
		/* (other forms: by select) */
		r = select(ggml_step(g, binop(SKOP_SUB, O(1).t, O(0).t, ne)), O(1).t, O(0).t, ne);   /* b > a ? b : a (NaN in a: a) */
		if (is_floatish(b.dtype) && !(b.kind == SK_STEP_OP && (b.op == SKOP_CONSTANT || b.op == SKOP_FULL))) r = select(full_f32(nan01(f32(O(1).t)), ne), O(1).t, r, ne);   /* (NaN in b: b) */
		r = as_dt(r, dt);
		break;
	}
	case SKOP_SUM: {
		const sk_step &x = p->steps[s.operands[0]];
		bool all = s.iv[1] != 0;
		{   /* the sum over the chosen experts of their weighted outputs [k, 1, hid] (a reshape of [hid, k, 1]): views of the k rows added one after the
			 * other, as llama.cpp writes it (ggml-vulkan adds them in one kernel, MULTI_ADD); the summation order is free */
			ggml_tensor *e = O(0).t;
			if (!all && s.niv == 3 && s.iv[2] == 0 && x.ndim == 3 && x.dims[1] == 1 && e && e->op == GGML_OP_RESHAPE && e->src[0]->type == GGML_TYPE_F32 && e->src[0]->ne[2] == 1
				&& e->src[0]->ne[1] == x.dims[0] && e->src[0]->ne[1] > 1 && e->src[0]->ne[1] <= 16 && ggml_is_contiguous(e->src[0]) && gf) {
				ggml_tensor *m = e->src[0];
				std::vector<ggml_tensor *> rows;
				for (int64_t k = 0; k < m->ne[1]; k++) { rows.push_back(ggml_view_2d(g, m, m->ne[0], 1, m->nb[2], (size_t)k * m->nb[1])); ggml_build_forward_expand(gf, rows.back()); }
				ggml_tensor *acc = rows[0];
				for (size_t k = 1; k < rows.size(); k++) { acc = ggml_add(g, acc, rows[k]); ggml_build_forward_expand(gf, acc); }
				early.insert(acc);
				bool same = acc->ne[0] == ne[0] && acc->ne[1] == ne[1] && acc->ne[2] == ne[2] && acc->ne[3] == ne[3];
				r = as_dt(same ? acc : shaped(acc, ne), dt);   /* (no reshape node when none is needed: the residual add that follows joins the adds) */
				break;
			}
		}
		bool red[SK_MAX_NDIM] = {};
		int xn = x.ndim;
		if (all) for (int a = 0; a < xn; a++) red[a] = true;
		else for (uint32_t k = 2; k < s.niv; k++) red[s.iv[k]] = true;
		/* (widen round 6) reduced axes innermost in memory, with others reduced too: those first, as the rows of the value where it lies (no copy),
		 * and the rest of the sum on that smaller result. Permuted whole first, batch norm's sums over (N, H, W) per channel copied every
		 * activation of ResNet-50's backward pass (most of its 147 ms of element-by-element copies) */
		const int64_t *xd = x.dims;
		int64_t dims2[SK_MAX_NDIM];
		ggml_tensor *src = f32(O(0).t);
#ifdef SKEIN_GGML_CUDA_KERNELS
		{   /* (compiler 4) ggml-cuda, the reduced axes the leading ones (outermost in memory), the kept ones the rest: the plugin's sum of the rows where
			 * the value lies (VIS_COLSUM), no copy. Below, the reduced axes were made innermost by a transposing copy of the whole value, then summed
			 * as rows: every bias's and broadcast's gradient in a training step (a 12-layer encoder at 8,192 tokens: 51 copies of 1,888 MB, 12.4 ms of
			 * its 108 ms step) */
			int lead = 0;
			while (lead < xn && red[lead]) lead++;
			bool rest_kept = lead > 0 && lead < xn;
			for (int a = lead; a < xn && rest_kept; a++) rest_kept = !red[a];
			/* (BFloat16 values, autocast's gradients: read as they are, summed in Float32, as torch's; not a Float32 copy first) */
			ggml_tensor *x16 = O(0).t && O(0).t->type == GGML_TYPE_BF16 && ggml_is_contiguous(O(0).t) ? O(0).t : nullptr;
			/* (compiler 4) a Float32 widening of a BFloat16 value (autocast's cast into the sum: the sum is of its Float32 set): the BFloat16 value
			 * read as it is, its widening left to its other readers or to none. The chess step's (512 wide, 256 rows of 128) feed-forward bias
			 * gradients read a Float32 copy of each [32768, 2048] gradient: a conversion of 479 us and a sum over twice the bytes per layer on the 3090 */
			if (!x16 && O(0).t && own_op(O(0).t) && O(0).t->src[0] && O(0).t->src[0]->type == GGML_TYPE_BF16 && ggml_is_contiguous(O(0).t->src[0])
				&& ggml_nelements(O(0).t->src[0]) == ggml_nelements(O(0).t))
				for (const VisOp &cv : pl->vis_ops) if ((const void *)&cv == custom_params(O(0).t).userdata) { if (cv.kind == VIS_TO_F32) x16 = O(0).t->src[0]; break; }
			if (cuda && rest_kept && (x16 || ggml_is_contiguous(src)) && ggml_nelements(src) > 0) {
				int64_t rows = 1, cols = 1;
				for (int a = 0; a < xn; a++) (a < lead ? rows : cols) *= x.dims[a];
				VisOp op;
				op.kind = VIS_COLSUM; op.N = rows; op.C = cols; op.io16 = x16 ? 1 : 0;
				pl->colsum_bf16 += x16 ? 1 : 0;
				pl->vis_ops.push_back(op);
				pl->own_ops = true;
				ggml_tensor *args[1] = { x16 ? x16 : src };
				r = as_dt(shaped(ggml_custom_4d(g, GGML_TYPE_F32, cols, 1, 1, 1, args, 1, own_op_cpu, 1, &pl->vis_ops.back()), ne), dt);
				break;
			}
			/* (compiler 4) a sum of every element of a large value: its columns of C summed where they lie (VIS_COLSUM, in parts), then those C. One
			 * row of every element was ggml's SUM_ROWS of one row, one block of threads over the whole value: the clip's norm of each gradient in
			 * a training step (the chess encoder: 153 of them, 6.7 ms of its 31 ms step) */
			int64_t nall = ggml_nelements(src), C = 0;
			for (int64_t c = 1024; c >= 64 && !C; c /= 2) if (nall % c == 0 && nall / c >= 64) C = c;
			if (cuda && lead == xn && C && (x16 || ggml_is_contiguous(src))) {
				VisOp op;
				op.kind = VIS_COLSUM; op.N = nall / C; op.C = C; op.io16 = x16 ? 1 : 0;
				pl->vis_ops.push_back(op);
				pl->own_ops = true;
				ggml_tensor *args[1] = { x16 ? x16 : src };
				ggml_tensor *cs = ggml_custom_4d(g, GGML_TYPE_F32, C, 1, 1, 1, args, 1, own_op_cpu, 1, &pl->vis_ops.back());
				r = as_dt(shaped(ggml_sum_rows(g, cs), ne), dt);
				break;
			}
		}
#endif
		{
			int tail = 0;
			while (tail < xn && red[xn - 1 - tail]) tail++;
			bool more = false;
			for (int a = 0; a < xn - tail; a++) more = more || red[a];
			if (tail > 0 && more && xn <= 4 && ggml_nelements(src) > 0 && ggml_is_contiguous(src)) {
				int64_t inner = 1, rest = 1;
				for (int a = 0; a < xn; a++) { if (a >= xn - tail) inner *= x.dims[a]; else rest *= x.dims[a]; }
				src = ggml_sum_rows(g, ggml_reshape_2d(g, src, inner, rest));
				xn -= tail;
				int64_t gne[4] = { 1, 1, 1, 1 };
				for (int a = 0; a < xn; a++) { dims2[a] = x.dims[a]; gne[xn - 1 - a] = x.dims[a]; }
				src = ggml_reshape_4d(g, src, gne[0], gne[1], gne[2], gne[3]);
				xd = dims2;
			}
		}
		/* the reduced axes innermost, then one sum of rows */
		int64_t axes[SK_MAX_NDIM] = { 0, 1, 2, 3 }; int na = 0;
		for (int a = 0; a < xn; a++) if (!red[a]) axes[na++] = a;
		for (int a = 0; a < xn; a++) if (red[a]) axes[na++] = a;
		ggml_tensor *t = permute(*this, src, xn, axes, xd);
		int64_t kept = 1, n = 1;
		for (int a = 0; a < xn; a++) { if (red[a]) n *= xd[a]; else kept *= xd[a]; }
		if (n == 0) { r = as_dt(filled(ne, 0.0f), dt); break; }   /* (a sum of nothing: ggml-metal's SUM_ROWS writes nothing for rows of length 0, round 46) */
		t = ggml_sum_rows(g, ggml_reshape_2d(g, t, n, kept));
		r = as_dt(shaped(t, ne), dt);
		break;
	}
	case SKOP_MATMUL: {
		/* (compiler 4) a product that accumulates and writes Float32 from BFloat16 operands (iv[1]: libskein's compute-dtypes pass, where this
		 * translation declared a Float32 step at 'medium' as BFloat16 copies of its operands, own_matmul()'s to16): the BFloat16 product
		 * writing its Float32 sums, as to16's was. A result dtype other than Float32 is not one this plugin declares */
		const bool wide32 = s.niv >= 2 && s.iv[1] == SK_FLOAT32 && s.dtype == SK_FLOAT32;
		if (s.niv >= 2 && !wide32) return no("a product with a result dtype of %d", (int)s.iv[1]);
		/* (compiler 4, autocast) an operand of BFloat16 dtype held in Float32 (an attention gradient's dq, dk and dv, written as its kernel sums
		 * them): converted to the BFloat16 it is (own_convert, in its bytes' order: a transposed view stays a view), so that the product is
		 * of BFloat16 operands, as autocast's; it was a product of mixed operands, each copied and cast on ggml's slow paths */
		struct Back { Val *v = nullptr; ggml_tensor *t = nullptr; ~Back() { if (v) v->t = t; } } back16[2];
		if (cuda && s.noperands >= 2)
			for (int j = 0; j < 2; j++) {
				Val &o = O(j);
				if (o.dt != SK_BFLOAT16 || !o.t || o.t->type != GGML_TYPE_F32) continue;
				/* (compiler 4) one conversion of the same bytes for every product that reads them: the gradient's dx product and its dW product
				 * (the chess step: two conversions of each layer's [32768, 1536] qkv gradient, 2 x 358 us). These values are a backward kernel's,
				 * read by the products right after it; the forward's casts stay each product's own, below */
				ggml_tensor *in = o.t, *flat = in;
				bool tr = (in->op == GGML_OP_TRANSPOSE || in->op == GGML_OP_PERMUTE) && in->src[0];
				if (tr) flat = in->src[0];
				ggml_tensor *root = flat; size_t off = 0;
				while (ggml_is_contiguous(root) && (root->op == GGML_OP_RESHAPE || root->op == GGML_OP_VIEW) && root->src[0] && ggml_is_contiguous(root->src[0])) {
					if (root->op == GGML_OP_VIEW) { size_t o; memcpy(&o, root->op_params, sizeof o); off += o; }
					root = root->src[0];
				}
				const bool keyed = ggml_is_contiguous(flat) && (!tr || ggml_nelements(flat) == ggml_nelements(in));
				ggml_tensor *c = nullptr;
				if (keyed) {
					auto &e = bf16_of_grad[{ root, off, ggml_nelements(flat) }];
					if (!e) e = own_convert(root == flat ? flat : ggml_view_1d(g, root, ggml_nelements(flat), off), GGML_TYPE_BF16);
					if (e) {
						c = ggml_reshape_4d(g, e, flat->ne[0], flat->ne[1], flat->ne[2], flat->ne[3]);
						if (tr && in->op == GGML_OP_TRANSPOSE) c = ggml_transpose(g, c);
						else if (tr) { const int32_t *ax = (const int32_t *)in->op_params; c = ggml_permute(g, c, ax[0], ax[1], ax[2], ax[3]); }
					}
				} else c = own_convert(o.t, GGML_TYPE_BF16);   /* (each product its own: one shared by the forward product and dW's held the
				                                                * copy from the forward to the backward beside its Float32 value, 36 bytes a
				                                                * token per model dimension, not 34; torch's autocast shares only weights' casts) */
				if (!c) continue;
				back16[j].v = &o; back16[j].t = o.t;
				o.t = c;
			}
		if (auto jt = join_of.find(i); jt != join_of.end()) {   /* one of joined products: its rows of the one product */
			Join &J = joins[jt->second];
			ggml_tensor *x = O(0).t;
			if (!x) return no("a joined product's activation is not made");
			if (!J.r) {
				struct Part { const uint8_t *b; int64_t n; int dt; };   /* (a weight's bytes, its elements, its dtype: Float32, or narrow widened when joined) */
				std::vector<Part> parts;
				for (int32_t q : J.params) parts.push_back({ check ? nullptr : param_bytes(p, q), J.K * p->steps[q].dims[0], p->steps[q].dtype });
				if (!check) for (auto &pt : parts) if (!pt.b) return no("a joined product's weight is not in host memory");
				int64_t wne[4] = { J.K, J.N, 1, 1 };
				std::string key = std::string("join:") + ggml_type_name(J.type);
				for (auto &pt : parts) { char b[24]; snprintf(b, sizeof b, ":%p", (const void *)pt.b); key += b; }
				HostFill f;
				if (!check && !have_weight(J.type, wne, key)) f = [parts, type = J.type](uint8_t *d) {
					size_t o = 0;
					for (const Part &pt : parts) {
						if (type != GGML_TYPE_F32 || pt.dt == SK_FLOAT32) { size_t nb = (size_t)pt.n * ggml_type_size(type); memcpy(d + o, pt.b, nb); o += nb; continue; }
						float *y = (float *)(d + o);
						par_for(pt.n, 4096, [&](int64_t lo, int64_t hi) {
							if (pt.dt == SK_FLOAT16) ggml_fp16_to_fp32_row((const ggml_fp16_t *)pt.b + lo, y + lo, hi - lo);
							else ggml_bf16_to_fp32_row((const ggml_bf16_t *)pt.b + lo, y + lo, hi - lo);
						});
						o += (size_t)pt.n * 4;
					}
				};
				ggml_tensor *W = host_weight(J.type, wne, std::move(f), key);
				bool same = true;   /* (the captured tensors as they are: 'drop' reads them again) */
				for (const Part &pt : parts) same = same && (J.type != GGML_TYPE_F32 || pt.dt == SK_FLOAT32);
				if (same && !check) { auto &sl = pl->wjoined[W]; for (int32_t q : J.params) sl.push_back(p->steps[q].index); }   /* (their slots) */
				ggml_tensor *xa = f32(cont(x));
				xa = ggml_reshape_2d(g, xa, J.K, ggml_nelements(xa) / J.K);
				/* (exact where the separate products would be: Float32 weights, several rows, a precision above the device's batched products') */
				const bool ex = J.type == GGML_TYPE_F32 && xa->ne[1] > 1 && J.prec > prod_prec && (prod_prec == SK_PRECISION_HIGH || (chunk_rows && J.prec >= SK_PRECISION_HIGH));
				if (ex) J.r = mul_mat_exact(W, xa);
				else J.r = scaled_mm(bindable(W), bindable(xa), [&](ggml_tensor *w, ggml_tensor *x) { return mul_mat_f32(w, x, nullptr, J.prec); });
			}
			size_t m = 0;
			while (J.steps[m] != i) m++;
			const int64_t n = p->steps[J.params[m]].dims[0];
			ggml_tensor *view = ggml_view_2d(g, J.r, n, J.r->ne[1], J.r->nb[1], (size_t)J.off[m] * ggml_element_size(J.r));
			r = as_dt(shaped(view, ne), dt);
			break;
		}
		const sk_step &a = p->steps[s.operands[0]], &bs = p->steps[s.operands[1]];
		/* Float32 products at a precision above the device's batched products' (product_class()): 'highest' where those are 'high' by three
		 * products (mul_mat_exact()); 'high' and 'highest' where they are less, in parts of the rows its Float32 kernels take (mul_mat_rows()) */
		auto widened = [&](int32_t k) {   /* (a Float32 value cast from Float16, BFloat16 or blocks: exact in the device's narrower inputs, as product_class()'s check) */
			for (int hop = 0; hop < 8 && k >= 0; hop++) {
				const sk_step &x = p->steps[k];
				if (x.kind != SK_STEP_OP) return false;
				if (x.op == SKOP_CAST) { int src = p->steps[x.operands[0]].dtype; return src == SK_FLOAT16 || src == SK_BFLOAT16 || SK_DTYPE_IS_QUANT(src); }
				if (x.op != SKOP_RESHAPE && x.op != SKOP_PERMUTE_DIMS && x.op != SKOP_BROADCAST_TO && x.op != SKOP_CONTIGUOUS) return false;
				k = x.operands[0];
			}
			return false;
		};
		const int want = a.dtype == SK_FLOAT32 && bs.dtype == SK_FLOAT32 && !widened(s.operands[0]) && !widened(s.operands[1]) ? sk_step_precision(p, &s) : 0;
		/* (round 83) one row: a mat-vec, whose kernels multiply in Float32 on every ggml device (no TF32): exact as it is, no split into parts.
		 * The recipe gate's Float32 Generator decoded at 9.7 tok/s on ggml-cuda (three products and the splits a step) against 40 on Vulkan */
		const bool one_row = O(0).t && ggml_nelements(O(0).t) == O(0).t->ne[0];
		bool exact = !one_row && want > prod_prec && (prod_prec == SK_PRECISION_HIGH || (chunk_rows && want >= SK_PRECISION_HIGH));
		if (a.ndim < 2 || bs.ndim < 2) {   /* numpy's vectors: a [K] one row; b [K] one column ([.., K] x [K]: the rows of a against it) */
			if (bs.ndim > 2 || (bs.ndim == 2 && a.ndim != 1)) return no("a product of a vector and a batch of matrices");
			ggml_tensor *xa = f32(cont(O(0).t)), *bt = f32(cont(O(1).t));
			int64_t K = a.dims[a.ndim - 1];
			ggml_tensor *w = bs.ndim == 1 ? ggml_reshape_2d(g, bt, K, 1) : copy(ggml_transpose(g, bt));
			ggml_tensor *x2 = K == 0 ? nullptr : ggml_reshape_2d(g, xa, K, ggml_nelements(xa) / K);
			r = K == 0 || ggml_nelements(w) == 0 || ggml_nelements(x2) == 0 ? filled(ne, 0.0f) : exact ? mul_mat_exact(w, x2) : scaled_mm(w, x2, [&](ggml_tensor *w2, ggml_tensor *x3) { return ggml_mul_mat(g, w2, x3); });
			r = as_dt(shaped(r, ne), dt);
			break;
		}
		ggml_tensor *wt;
		bool direct = false;   /* the Q8_1 activation's source handed to ggml's integer product, which quantises it itself */
		int64_t mmq_pad = 0;   /* rows of padding that make a product ggml-cuda's MMQ (Plan::mmq_from) */
		/* the products of a mixture's chosen experts: matmul(x, permute(cast(take(W, ids, 0)), [0, 2, 1])), W [experts, out, in] (block-quantised
		 * on Vulkan, as the product with a dequantised weight below), x [1 or k, 1, in]: ggml_mul_mat_id reads the chosen experts where they are */
		/* a: the dequantisation of a Q8_1 activation (a model with llama.cpp's numerics). ggml's integer products quantise their activation to Q8_1
		 * (CUDA, and the CPU's for Q4_0/Q5_0/Q8_0 and Q4_1/Q5_1 weights): of these values that gives back exactly the same q and d, so the weight is
		 * used as it is; the CPU's K-quant products quantise to 256-blocks (Q8_K), which these values are not: a dense weight there */
		bool aq = a.kind == SK_STEP_OP && a.op == SKOP_CAST && p->steps[a.operands[0]].kind == SK_STEP_OP && p->steps[a.operands[0]].op == SKOP_CAST
			&& p->steps[a.operands[0]].dtype == SK_Q8_1;
		/* (the batch form: ids [B, T * k], x [B, T * k, 1, in], the permute [0, 1, 3, 2]: the same product over every id in a row). Whether it is one: mul_mat_id_of() */
		if (mul_mat_id_of(p, i, pl->dev)) {
			const sk_step &cs = p->steps[bs.operands[0]];
			const sk_step *tk = cs.kind == SK_STEP_OP && cs.op == SKOP_CAST ? &p->steps[cs.operands[0]] : &cs;
			int nd = bs.ndim;
			if (!v[tk->operands[0]].t || !v[tk->operands[1]].t) return no("the experts or the ids of an indexed product are no value here");
			{
				ggml_tensor *W = v[tk->operands[0]].t, *ids = v[tk->operands[1]].t;
				int64_t k = 1, rows = 1, K = a.dims[nd - 1];
				for (int d = 0; d < nd - 2; d++) { k *= p->steps[tk->operands[1]].dims[d]; rows *= a.dims[d]; }
				{
					/* (ggml-cuda's integer product for one token, MMVQ, quantises the activation's source itself: no quantise/dequantise pair; see below) */
					ggml_tensor *src_ = aq && !float_qmm ? v[p->steps[a.operands[0]].operands[0]].t : O(0).t;
					/* (round 3) the experts a token chose, as ggml_mul_mat_id wants them: ids [n_used, n_tokens]. The ids of a mixture are the reshape of the router's
					 * top-k indices [.., T, n_used] to one row of T * n_used: with the router's last dimension as n_used, the product is the one llama.cpp builds,
					 * which ggml-cuda and ggml-vulkan run per expert over the tokens that chose it (prefill reads each expert once) and not, as n_tokens = 1 with
					 * T * n_used ids, as a mat-vec for every token and expert (every chosen expert's weights read again for every token) */
					int64_t n_used = k;
					{
						const sk_step &is = p->steps[tk->operands[1]];
						if (is.kind == SK_STEP_OP && is.op == SKOP_RESHAPE) {
							const sk_step &rs = p->steps[is.operands[0]];
							int64_t last = rs.ndim >= 2 ? rs.dims[rs.ndim - 1] : 0, n = 1;
							for (int d = 0; d < rs.ndim; d++) n *= rs.dims[d];
							if (last > 0 && n == k && k % last == 0 && rows == k) n_used = last;
						}
					}
					/* (archs round 8) ggml-metal's grouped product of 32 tokens or more maps the ids with kernel_mul_mm_id_map0_ne20_N, a kernel made for some
					 * counts N of experts a token only (SKEIN_METAL_MAP0_NE20: read by CMakeLists.txt from the ggml-metal.metal the plugin is built against;
					 * llama.cpp 1269cb1ff: 1, 2, 4, 5, 6, 8, 10, 16, 22), and its supports_op says yes for the others: compiling the pipeline failed at run time
					 * (kernel_mul_mm_id_map0_ne20_3: Gemma 4's experts_grouped.phpt at T = 100). Another count: one expert a row, the same product.
					 * experts_grouped_counts.phpt runs every count from 1 to 23 */
					if (metal && n_used > 1 && k / n_used >= 32) { static const int64_t ok[] = { SKEIN_METAL_MAP0_NE20 }; bool has = false; for (int64_t o : ok) has |= o == n_used; if (!has) n_used = 1; }
					if (n_used > 1023) n_used = 1;   /* (archs round 6: ggml-cuda's id helper keeps the experts a token uses in 10 bits and asserts above; each of the k rows has its own expert and activation, so any split of k into [n_used, n_tok] is the same product) */
					const int64_t n_tok = k / n_used;
					/* grouped products of more than 8 tokens: ggml-cuda's MMQ for Q4_K/Q5_K sums the minimums with the float sum of the activation it is given; given the
					 * dequantised Q8_1 values (as a dense Q4_K product of many rows is, above) it is the definition's product, given the source it differs from it by
					 * about 1% of the largest value (Granite 3B's experts, measured: runs/archs/round4.md) */
					if (n_tok > 8 && (W->type == GGML_TYPE_Q4_K || W->type == GGML_TYPE_Q5_K)) src_ = O(0).t;
					ggml_tensor *&ids2 = expert_act[{ ids, -1 }];   /* (the ids, too, one tensor for every product of the experts) */
					if (!ids2) ids2 = ggml_reshape_2d(g, cont(ids), n_used, n_tok);
					ggml_tensor *&b2 = expert_act[{ src_, rows }];   /* (one tensor for the gate and the up products: ggml-cuda fuses them with their GLU when they read the same) */
					if (!b2) b2 = rows == k ? ggml_reshape_3d(g, f32(cont(src_)), K, n_used, n_tok) : ggml_reshape_3d(g, f32(cont(src_)), K, rows, 1);
					ggml_tensor *rid = runs(ggml_mul_mat_id(g, W, b2, ids2));   /* [out, k, 1] */
					if (rid) { if (!check) pl->indexed++; r = as_dt(shaped(rid, ne), dt); break; }
					/* (the device's ggml does not run it: its supports_op) the gather is made below after all, and refused past 2^31 as every value made is (ne_of()) */
					if (too_many(*tk)) return false;
				}
			}
		}
		/* b = permute(W, [.., 1, 0]) of a weight (or of its dequantisation): ggml_mul_mat(W, a) reads W as it is */
		ggml_tensor *post = nullptr;   /* a weight q * g or q / g of a block-quantised q and a scalar g (NVFP4 with its global scale): the product with
		                                * q, then times or by g (the weight stays in its blocks) */
		bool post_div = false;
		if (bs.kind == SK_STEP_OP && bs.op == SKOP_PERMUTE_DIMS && bs.ndim == 2 && bs.iv[0] == 1 && bs.iv[1] == 0) {
			int32_t wk = bs.operands[0];
			{
				const sk_step &m = p->steps[wk];
				auto qcast = [&](int32_t k) { const sk_step &c = p->steps[k]; return c.kind == SK_STEP_OP && c.op == SKOP_CAST && v[c.operands[0]].t && ggml_is_quantized(v[c.operands[0]].t->type); };
				if (m.kind == SK_STEP_OP && (m.op == SKOP_MUL || m.op == SKOP_DIV) && qcast(m.operands[0]) && p->steps[m.operands[1]].ndim == 0 && v[m.operands[1]].t
					&& is_floatish(p->steps[m.operands[1]].dtype)) {
					post = f32(v[m.operands[1]].t); post_div = m.op == SKOP_DIV; wk = m.operands[0];
				}
			}
			wt = v[wk].t;
			const sk_step &src = p->steps[wk];
			bool qc = src.kind == SK_STEP_OP && src.op == SKOP_CAST && v[src.operands[0]].t && ggml_is_quantized(v[src.operands[0]].t->type);
			/* (round 83) a Float16 or BFloat16 weight widened to Float32 for a Float32 activation (a model holding its weights narrow, computing in
			 * Float32): the product reads the narrow weight as it is (ggml's products of a narrow weight and a Float32 activation, accumulated in
			 * Float32; the weight's values are exact in either dtype), not a Float32 copy of it. Several rows may take the activation rounded to the
			 * weight's dtype on the tensor cores, which the product's precision must allow (Float16: high, BFloat16: medium); under a higher one the
			 * Float32 weight, for one row too, so that a model's plans hold one copy of it (a decode step's narrow weight next to a prefill's
			 * Float32 one held both). Not on ggml-cpu, which would round the activation to the weight's dtype for every product: there the Float32
			 * weight, once */
			ggml_tensor *nw = src.kind == SK_STEP_OP && src.op == SKOP_CAST && src.dtype == SK_FLOAT32 && !cpu ? v[src.operands[0]].t : nullptr;
			const int ndt = nw ? p->steps[src.operands[0]].dtype : 0;
			if (nw && ((nw->type == GGML_TYPE_F16 && ndt == SK_FLOAT16) || (nw->type == GGML_TYPE_BF16 && ndt == SK_BFLOAT16))
				&& sk_step_precision(p, &s) <= (ndt == SK_FLOAT16 ? SK_PRECISION_HIGH : SK_PRECISION_MEDIUM)) wt = nw;
			else if (!qc && src.kind == SK_STEP_OP)   /* a weight made of captured tensors (FP8 times its scales): once, when the plan is made */
				if (ggml_tensor *fw = folded(wk)) wt = fw;
			if (!wt) return no("a product whose weight is not made");
			if (qc) {
				wt = v[src.operands[0]].t;
				ggml_type wq = wt->type;
				bool q8_dot = aq && (!cpu || cpu_dot_q8(wq, p));
				/* ggml quantises the activation itself (to the same q and d, but where x / d is within an ulp of a half-integer: its division or rounding mode;
				 * within the contract of Q8_1's products): give it the unquantised source, no quantise/dequantise pair. MMQ's Q4_K/Q5_K (more than 8 rows on
				 * CUDA) take it too from ternary round 3 (below) */
				int64_t rows = ggml_nelements(v[s.operands[0]].t) / v[s.operands[0]].t->ne[0];
				auto mf = pl->mmq_from.find((int)wq);
				if (cuda && q8_dot && !float_qmm && mf != pl->mmq_from.end() && mf->second > 0 && rows >= mf->second && rows <= 8 && wt->ne[2] == 1 && wt->ne[3] == 1) mmq_pad = 9 - rows;
				/* (archs round 3) Q4_0 and Q5_0 too, for any number of rows (not Q4_1: the AWQ products are bit for bit those of a Q4_1 file, awq_products.phpt). Their
				 * offset is folded with the float sum of the original activation, which ggml-cuda's Q8_1 holds and the quantised values' sum is not: ggml quantising
				 * the source itself is llama.cpp's product as it is (Gemma 2's Q4_0 files: the greedy tokens left llama.cpp's with the dequantised activation) */
				/* (ternary round 2) Q2_0 too: ggml's MMQ reads its codes as the signed values (-1 .. 2, no offset, no sum of the activation), so
				 * ggml quantising the source is the product of the Q8_1 cast's q and d. It was quantised, held as Q8_0 and dequantised first: 26 + 10
				 * ms of copies in the 27B's prefill of 512 tokens (768 cpy_f32_q8_0 and get_rows), then quantised again by MMQ */
				bool q2 = false;
#ifdef SKEIN_GGML_HAS_Q2_0
				q2 = wq == GGML_TYPE_Q2_0;
#endif
				/* (ternary round 3) Q4_K and Q5_K on ggml-cuda too: ggml 1.0's MMQ quantisation (quantize_mmq_q8_1, layout DS4 for these) quantises the
				 * source as llama.cpp does (d of each 32 values in Float32, d and d times the sum of the quantised values kept in Float16): not the cast's
				 * dequantised values' bits (1e-5 to 4e-5 of the largest value apart), as near the reference's product of the cast (both about 2e-4,
				 * tests/ggml/q8k_direct.phpt). The dequantised values were given before, and q8_round's pass before each product (3.2 ms of Llama 3.1
				 * 8B's prefill of 512) is gone; option q8k_direct=off keeps it */
				const bool k_direct = cuda && pl->q8k_direct && (wq == GGML_TYPE_Q4_K || wq == GGML_TYPE_Q5_K);
				if (q8_dot && !float_qmm && (cpu || (rows <= 8 && !mmq_pad) || q2 || k_direct || wq == GGML_TYPE_Q8_0 || wq == GGML_TYPE_Q6_K || wq == GGML_TYPE_Q4_0 || wq == GGML_TYPE_Q5_0)) direct = true;
#if defined(SKEIN_GGML_CUDA_KERNELS) && defined(SKEIN_GGML_HAS_Q2_0)
				/* (ternary round 2) a Q2_0 weight under the Q8_1 products ('llama.cpp', 'mixed'), q2s_rows activation rows, ggml-cuda: the plugin's own
				 * product (ternary.cu): the same Q8_1 quantisation of the activation's source and integer sums, by the int8 tensor cores, the blocks
				 * added in a fixed order (a row's bits whatever the rows). The weight repacked once, when it is uploaded (2.25 bits a weight, as Q2_0) */
				if (cuda && q8_dot && !float_qmm && wq == GGML_TYPE_Q2_0 && rows >= pl->q2s_from && rows <= pl->q2s_to && q4k_mma_dev() && wt->ne[2] == 1 && wt->ne[3] == 1
					&& wt->ne[0] % 64 == 0) {
					const uint8_t *qb = param_bytes(p, src.operands[0]);
					if (qb || check) {
						const int64_t K = wt->ne[0], N = wt->ne[1];
						HostFill wf;
						if (!check) wf = [K, N, qb](uint8_t *d) { par_for(skein_q2s_groups(N), 1, [&](int64_t lo, int64_t hi) { skein_q2s_repack(qb, d, K, N, lo, hi); }, K * 32); };
						int64_t wne[4] = { (int64_t)skein_q2s_bytes(K, N), 1, 1, 1 };
						char key[64]; snprintf(key, sizeof key, "q2s:%p", (const void *)qb);
						ggml_tensor *wd = host_weight(GGML_TYPE_I8, wne, std::move(wf), key);
						ggml_tensor *xa = cont(f32(aq ? v[p->steps[a.operands[0]].operands[0]].t : O(0).t));
						xa = ggml_reshape_2d(g, xa, K, ggml_nelements(xa) / K);
						ggml_tensor *args[2] = { xa, wd };
						pl->own_ops = true;
						r = as_dt(shaped(ggml_custom_4d(g, GGML_TYPE_F32, N, xa->ne[1], 1, 1, args, 2, own_op_cpu, 1, &q2s_own), ne), dt);
						break;
					}
				}
#endif
#ifdef SKEIN_GGML_CUDA_KERNELS
				/* numerics 'exact' at matmul precision 'medium' (prefer 'speed'), ggml-cuda: a Q4_K weight stays Q4_K (as ggml holds it, 4.5 bits a weight) and the
				 * product is the plugin's own (marlin.cu, marlin_q4k.cuh: the activation scaled per row and superblock by a power of two and rounded to fp16,
				 * the weight's values in fp16, fp32 sums; |error| about 1e-4 of sum |w x| against 'medium's 2^-8): no dense weight. Numerics 'mixed': the
				 * same for products of mma_from .. mma_to activation rows, of the Q8_1 activation's source (no quantisation), instead of ggml's MMVQ/MMQ.
				 * Deterministic: the K slices' sums added in order (else atomicAdd) */
				bool mixed_mma = q8_dot && p->numerics == SK_NUMERICS_MIXED && rows >= pl->mma_from && rows <= pl->mma_to;
				if (cuda && (!q8_dot || mixed_mma) && !float_qmm && wq == GGML_TYPE_Q4_K && pl->q4k_mma && q4k_mma_dev() && wt->ne[2] == 1 && wt->ne[3] == 1 && wt->ne[0] % 256 == 0
					&& wt->ne[1] % 128 == 0 && (mixed_mma || sk_step_precision(p, &s) == SK_PRECISION_MEDIUM)) {
					/* the weight as ggml holds it (round 34; it was repacked, and a model whose products use both kernels held it twice); its scales
					 * checked once for the kernel's range (|w| <= 256, else the dense weight below) */
					const uint8_t *qb = param_bytes(p, src.operands[0]);
					const int64_t K = wt->ne[0], N = wt->ne[1];
					static std::map<std::pair<const void *, int64_t>, bool> in_range;   /* (g_mu) */
					bool fine = check;
					if (qb && !check) {
						auto it = in_range.find({ qb, K * N });
						if (it == in_range.end()) {
							std::atomic<bool> ok{true};
							par_for(N, 1, [&](int64_t lo, int64_t hi) { if (!skein_q4k_mma_in_range(qb, K, lo, hi)) ok = false; }, K);
							it = in_range.emplace(std::make_pair((const void *)qb, K * N), ok.load()).first;
						}
						fine = it->second;
					}
					if (fine) {
						ggml_tensor *xa = cont(f32(mixed_mma ? v[p->steps[a.operands[0]].operands[0]].t : O(0).t));
						xa = ggml_reshape_2d(g, xa, K, ggml_nelements(xa) / K);
						ggml_tensor *args[2] = { xa, wt };
						pl->own_ops = true;
						r = as_dt(shaped(ggml_custom_4d(g, GGML_TYPE_F32, N, xa->ne[1], 1, 1, args, 2, own_op_cpu, 1, (void *)(intptr_t)(p->deterministic > 0 || pl->q4k_ordered)), ne), dt);
						break;
					}
				}
#endif
				/* a block type whose product the device has no kernel for (ggml-metal: NVFP4) is dequantised as well */
				const bool no_kernel = !runs(ggml_mul_mat(g, wt, f32(cont(O(0).t))));
				if (no_kernel) direct = false;   /* (the activation as the program has it: its own quantisation kept) */
				if ((!float_qmm && !q8_dot) || no_kernel) {   /* ggml-cuda and ggml-cpu would quantise the activation: the weight dequantised once, when the plan is made (ggml's to_float, then the cast's dtype: the cast exactly) */
					const uint8_t *qb = param_bytes(p, src.operands[0]);
					if (!qb && !check) return no("a block-quantised weight that is not in host memory");
					int64_t wne[4] = { wt->ne[0], wt->ne[1], wt->ne[2], wt->ne[3] }, n = ggml_nelements(wt);
					bool half = src.dtype == SK_FLOAT16;
					char key[48];   /* (checking, without the bytes: the step, not a null pointer that every weight would share, whatever its shape) */
					if (qb) snprintf(key, sizeof key, "dq:%p%s", (const void *)qb, half ? "h" : "");
					else snprintf(key, sizeof key, "dq:step%d%s", (int)src.operands[0], half ? "h" : "");
					auto memo = dq_made.find(key);
					if (memo != dq_made.end()) { wt = memo->second; goto dq_done; }   /* (a weight read by several products of the plan: dequantised once) */
					{
					bool made = have_weight(half ? GGML_TYPE_F16 : GGML_TYPE_F32, wne, key);
					HostFill dense;
					if (!made) dense = [n, row = wt->ne[0], wtype = wt->type, qb, half](uint8_t *d) { par_for(n, row, [&](int64_t lo, int64_t hi) {   /* (by rows: whole blocks) */
						const uint8_t *src = qb + (size_t)(lo / ggml_blck_size(wtype)) * ggml_type_size(wtype);
						if (!half) { ggml_get_type_traits(wtype)->to_float(src, (float *)d + lo, hi - lo); return; }
						std::vector<float> f((size_t)(hi - lo));
						ggml_get_type_traits(wtype)->to_float(src, f.data(), hi - lo);
						ggml_fp32_to_fp16_row(f.data(), (ggml_fp16_t *)d + lo, hi - lo);
					}); };
					wt = host_weight(half ? GGML_TYPE_F16 : GGML_TYPE_F32, wne, std::move(dense), key);
					dq_made[key] = wt;
					}
					dq_done:;
				}
			} else if (wt->type != GGML_TYPE_F16 && wt->type != GGML_TYPE_F32 && wt->type != GGML_TYPE_BF16) return no("a weight of type %s", ggml_type_name(wt->type));
			else if (cpu && wt->type != GGML_TYPE_F32 && a.dtype == SK_FLOAT32) wt = f32(wt);   /* ggml-cpu would round the activation to the weight's type: the weight in Float32 (exact) */
		} else if (bs.kind == SK_STEP_PARAM && bs.ndim == 2 && (bs.dtype == SK_FLOAT32 || bs.dtype == SK_FLOAT16 || bs.dtype == SK_BFLOAT16)
			&& (check || param_bytes(p, s.operands[1]))) {
			/* a captured weight [K, N] (an ONNX MatMul's): transposed (and widened to Float32, as the product read it) once, when the plan is
			 * made, not at every run */
			const uint8_t *pb = param_bytes(p, s.operands[1]);
			const int64_t K = bs.dims[0], N = bs.dims[1];
			const int src = bs.dtype, dst = SK_FLOAT32;
			int64_t wne[4] = { K, N, 1, 1 };
			char key[48]; snprintf(key, sizeof key, "tr:%p", (const void *)pb);
			HostFill f;
			if (!check && !have_weight(gtype(dst), wne, key)) f = [pb, K, N, src, dst](uint8_t *d) {
				const size_t sb = sk_dtype_bytes((sk_dtype)src, 1), db = sk_dtype_bytes((sk_dtype)dst, 1);
				par_for(N, 1, [&](int64_t lo, int64_t hi) { for (int64_t n = lo; n < hi; n++) sk_convert((sk_dtype)src, pb + (size_t)n * sb, N, (sk_dtype)dst, d + (size_t)(n * K) * db, 1, K); }, K);
			};
			wt = host_weight(gtype(dst), wne, std::move(f), key);
		} else {
#ifdef SKEIN_GGML_CUDA_KERNELS
			if (!direct && !mmq_pad && !post && a.dtype == SK_BFLOAT16 && bs.dtype == SK_BFLOAT16 && (dt == SK_BFLOAT16 || wide32) && O(0).t && O(0).t->type == GGML_TYPE_BF16
				&& v[s.operands[1]].t && v[s.operands[1]].t->type == GGML_TYPE_BF16) {
				ggml_tensor *xo = uncopied(O(0).t);
				if (ggml_tensor *own = own_matmul(ggml_transpose(g, uncopied(v[s.operands[1]].t)), xo, sk_step_precision(p, &s), exact, true, to_f32[i] != 0 || wide32)) {
					const int64_t *xn = xo->ne;
					r = ggml_is_contiguous(xo) ? ggml_reshape_4d(g, own, own->ne[0], xn[1], xn[2], xn[3]) : own;
					break;
				}
			}
#endif
			ggml_tensor *b = f32(v[s.operands[1]].t);
#ifdef SKEIN_GGML_CUDA_KERNELS
			if (O(0).t && (O(0).t->type == GGML_TYPE_F32 || O(0).t->type == GGML_TYPE_BF16) && a.dtype == SK_FLOAT32 && bs.dtype == SK_FLOAT32 && b->type == GGML_TYPE_F32) {
				ggml_tensor *xo = uncopied(O(0).t);
				if (ggml_tensor *own = own_matmul(ggml_transpose(g, uncopied(b)), xo, sk_step_precision(p, &s), exact)) {
					const int64_t *xn = xo->ne;
					r = as_dt(ggml_is_contiguous(xo) ? ggml_reshape_4d(g, own, own->ne[0], xn[1], xn[2], xn[3]) : own, dt);
					break;
				}
			}
#endif
			wt = copy(ggml_transpose(g, b));
		}
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* a BFloat16 weight as it is (b = permute(W): the product x W^T, a BFloat16 step's forward) of BFloat16 values: the product of views (own_matmul's bf16) */
		if (!direct && !mmq_pad && !post && a.dtype == SK_BFLOAT16 && bs.dtype == SK_BFLOAT16 && (dt == SK_BFLOAT16 || wide32) && wt && wt->type == GGML_TYPE_BF16 && O(0).t && O(0).t->type == GGML_TYPE_BF16
			&& bs.kind == SK_STEP_OP && bs.op == SKOP_PERMUTE_DIMS && bs.ndim == 2 && bs.iv[0] == 1 && bs.iv[1] == 0) {
			ggml_tensor *xo = uncopied(O(0).t);
			if (ggml_tensor *own = own_matmul(uncopied(wt), xo, sk_step_precision(p, &s), exact, true, to_f32[i] != 0 || wide32)) {
				const int64_t *xn = xo->ne;
				r = ggml_is_contiguous(xo) ? ggml_reshape_4d(g, own, own->ne[0], xn[1], xn[2], xn[3]) : own;
				break;
			}
		}
		/* (widen round 14) a weight as it is (the transpose of the product's operand, or a captured one's) and an activation that is a transposed view:
		 * the product of views, not a copy of the activation (x^T W^T, a training step's gradient of a product by its first operand) */
		if (!direct && !mmq_pad && !post && O(0).t && (O(0).t->type == GGML_TYPE_F32 || O(0).t->type == GGML_TYPE_BF16) && a.dtype == SK_FLOAT32 && bs.dtype == SK_FLOAT32
			&& (!ggml_is_contiguous(uncopied(O(0).t)) || !ggml_is_contiguous(uncopied(wt)) || (sk_step_precision(p, &s) <= SK_PRECISION_MEDIUM && trained_root(wt)))) {
			ggml_tensor *xo = uncopied(O(0).t);
			if (ggml_tensor *own = own_matmul(uncopied(wt), xo, sk_step_precision(p, &s), exact)) {
				const int64_t *xn = xo->ne;
				r = as_dt(ggml_is_contiguous(xo) ? ggml_reshape_4d(g, own, own->ne[0], xn[1], xn[2], xn[3]) : own, dt);
				break;
			}
		}
#endif
		ggml_tensor *xa = cont(direct ? v[p->steps[a.operands[0]].operands[0]].t : O(0).t);   /* a Float16 activation as it is: the product accumulates in Float32 either way */
		bool bf16_product = false;   /* (below: a large product at precision medium on the tensor cores in BFloat16) */
		/* (ggml-cuda gives every product of a Float16 activation to cuBLAS, which at Float32 precision first copies the whole weight to Float32: a
		 * Float32 activation keeps few rows on its own kernels. Not under numerics 'llama.cpp': there a Float16 product stays as llama.cpp's
		 * kernels take it, one row and several alike, the batch-identity gate's contract) */
		if (!(xa->type == GGML_TYPE_F16 && wt->type == GGML_TYPE_F16) || (cuda && p->numerics != SK_NUMERICS_LLAMACPP)) xa = f32(xa);
		if (wt->ne[0] != xa->ne[0]) return no("a product of mismatched shapes (the weight [%lld, %lld], the activation [%lld, %lld])", (long long)wt->ne[1], (long long)wt->ne[0], (long long)xa->ne[1], (long long)xa->ne[0]);
		/* (ggml broadcasts the weight's batch only: one activation for a batch of weights, the experts of a mixture; a batch of none is a batch) */
		auto spans = [](int64_t x, int64_t w) { return w ? x % w == 0 : x == 0; };
		if (!spans(xa->ne[2], wt->ne[2]) || !spans(xa->ne[3], wt->ne[3])) {
			int64_t b2 = xa->ne[2] == 1 ? wt->ne[2] : xa->ne[2], b3 = xa->ne[3] == 1 ? wt->ne[3] : xa->ne[3];   /* (numpy's broadcast: each batch dimension 1 or the result's) */
			if ((xa->ne[2] != b2 && xa->ne[2] != 1) || (wt->ne[2] != b2 && wt->ne[2] != 1) || (xa->ne[3] != b3 && xa->ne[3] != 1) || (wt->ne[3] != b3 && wt->ne[3] != 1))
				return no("a product whose batch dimensions do not broadcast");
			if (ggml_is_quantized(wt->type) && (wt->ne[2] != b2 || wt->ne[3] != b3)) return no("a product of a block-quantised weight broadcast over a batch");
			xa = rep(f32(xa), ggml_new_tensor_4d(g, GGML_TYPE_F32, xa->ne[0], xa->ne[1], b2, b3));
			if (wt->ne[2] != b2 || wt->ne[3] != b3) wt = rep(f32(wt), ggml_new_tensor_4d(g, GGML_TYPE_F32, wt->ne[0], wt->ne[1], b2, b3));
		}
		/* one weight for a batch of activations ([K, T, B]): the rows of the batch as the columns of one product ([K, T * B]); as a batch, ggml-cuda's
		 * products of a block-quantised weight read the weight once per batch entry (a batched decode step of a 27B model took B times as long).
		 * Not on Vulkan: there the batch form is the faster (a 2-row slot decode of Qwen3.5-0.8B: 136 tok/s as a batch, 48 flattened) */
		int64_t xne[4] = { xa->ne[0], xa->ne[1], xa->ne[2], xa->ne[3] };
		bool flat = cuda && wt->ne[2] == 1 && wt->ne[3] == 1 && xa->ne[2] * xa->ne[3] > 1;
		if (flat || (mmq_pad && xa->ne[2] * xa->ne[3] > 1)) xa = ggml_reshape_2d(g, xa, xne[0], xne[1] * xne[2] * xne[3]);
		if (mmq_pad) xa = ggml_pad(g, xa, 0, (int)mmq_pad, 0, 0);   /* (more than ggml's MMVQ limit: its MMQ; the padding's rows are dropped) */
		/* (ggml counts a view with one element per row, or one row, as contiguous whatever its element or row stride; ggml-cpu's MUL_MAT asserts unit
		 * strides, cuBLAS a row stride of at least a row: an outer product's [K = 1] operand of one row had a row stride of 0) */
		auto odd = [](const ggml_tensor *t) { return t->nb[0] != ggml_type_size(t->type) || t->nb[1] < t->nb[0] * (size_t)t->ne[0]; };
		if (odd(xa)) xa = ggml_cont(g, xa);
		if (!ggml_is_quantized(wt->type) && odd(wt)) wt = ggml_cont(g, wt);
		xa = bindable(xa);
		if (!ggml_is_quantized(wt->type)) wt = bindable(wt);
#ifdef SKEIN_GGML_PREC_ACC
		if (wt->type == GGML_TYPE_F32 && wt->ne[2] == 1 && wt->ne[3] == 1 && !mmq_pad && !post && hadamard_param(p, s.operands[1])) {
			/* x H with the normalised Hadamard matrix H (symmetric: ggml's product with it as the weight is x H): ggml's fast transform */
			r = ggml_mul_mat(g, wt, ggml_is_contiguous(xa) ? f32(xa) : ggml_cont(g, f32(xa)));
			ggml_mul_mat_set_hint(r, GGML_HINT_SRC0_IS_HADAMARD);
			if (flat) r = ggml_reshape_4d(g, r, r->ne[0], xne[1], xne[2], xne[3]);
			r = as_dt(r, dt);
			break;
		}
#endif
		if (wt->ne[0] == 0 || ggml_nelements(wt) == 0 || ggml_nelements(xa) == 0) {   /* (no products to sum: zeros; no result: nothing. ggml asserts on
			                                                                              * the first and divides by the weight's batch) */
			int64_t zne[4] = { wt->ne[1], xa->ne[1], xa->ne[2], xa->ne[3] };   /* (the activation's batch is the result's: the weight's spans it) */
			r = filled(zne, 0.0f);
		} else if ((exact || (!one_row && wt->type == GGML_TYPE_F32 && xa->type == GGML_TYPE_F32 && a.dtype == SK_FLOAT32 && bs.dtype == SK_FLOAT32 && !widened(s.operands[0])
		           && widened(s.operands[1]) && [&] { int w2 = sk_step_precision(p, &s); return w2 > prod_prec && (prod_prec == SK_PRECISION_HIGH || (chunk_rows && w2 >= SK_PRECISION_HIGH)); }()))
		           && wt->type == GGML_TYPE_F32 && xa->type == GGML_TYPE_F32) {
			/* (a weight widened from Float16 or BFloat16 that the plan holds in Float32, folded on the host, times a Float32 activation: a Float32
			 * product, held to its precision as the one of a Float32 weight; the device's own product of the narrow weight, its contract, is where
			 * the plan multiplies that weight as it is. Round 72: a SkeinLang recipe's f32(w.q_proj.weight) products, the activation rounded to
			 * TF32 on ggml-cuda, gave other tokens than the Generator's Float32 weights) */
			r = mul_mat_exact(wt, xa);
			if (mmq_pad) r = ggml_cont(g, ggml_view_2d(g, r, r->ne[0], r->ne[1] - mmq_pad, r->nb[1], 0));
			if (flat || mmq_pad) r = ggml_reshape_4d(g, r, r->ne[0], xne[1], xne[2], xne[3]);
			if (post) r = post_div ? ggml_div(g, r, post) : ggml_mul(g, r, post);
			r = as_dt(r, dt);
			break;
		} else if (cuda && sk_step_precision(p, &s) <= SK_PRECISION_MEDIUM && xa->type == GGML_TYPE_F32 && (wt->type == GGML_TYPE_F32 || wt->type == GGML_TYPE_BF16)
		           && !param_of.count(wt) && !(wt->view_src && param_of.count(wt->view_src)) && wt->ne[0] >= 64 && wt->ne[1] >= 64
		           && xa->ne[1] * xa->ne[2] * xa->ne[3] >= 64 && ggml_is_contiguous(wt) && ggml_is_contiguous(xa)) {
			/* (widen round 6) a large product of computed values (a training step's: activations, gradients, the weights cast from their masters) at
			 * precision medium (prefer 'speed''s default, measured within PyTorch's bfloat16 autocast): cuBLAS's BFloat16 product on the tensor
			 * cores, accumulated in Float32, its result rounded to BFloat16 as autocast's is. Held to Float32 (GGML_PREC_F32) it was a TF32 or
			 * Float32 product, a BFloat16 operand widened to Float32 for every product. A model's own weights keep their products (inference) */
			r = ggml_mul_mat(g, wt->type == GGML_TYPE_BF16 ? wt : ggml_cast(g, wt, GGML_TYPE_BF16), xa);
			bf16_product = true;
		} else r = ggml_mul_mat(g, wt, xa);
		if (r->op == GGML_OP_MUL_MAT && !bf16_product) ggml_mul_mat_set_prec(r, GGML_PREC_F32);
		if (r->op == GGML_OP_MUL_MAT && xa->type != GGML_TYPE_F32 && !runs(r)) { r = ggml_mul_mat(g, wt, f32(xa)); ggml_mul_mat_set_prec(r, GGML_PREC_F32); }
		if (r->op == GGML_OP_MUL_MAT && !runs(r) && !ggml_is_quantized(wt->type) && (wt->ne[2] != xa->ne[2] || wt->ne[3] != xa->ne[3])) {   /* (a device without this
			                                                                                                                       * broadcast: the weight repeated over the batch) */
			wt = rep(f32(wt), ggml_new_tensor_4d(g, GGML_TYPE_F32, wt->ne[0], wt->ne[1], xa->ne[2], xa->ne[3]));
			r = ggml_mul_mat(g, wt, f32(xa));
			ggml_mul_mat_set_prec(r, GGML_PREC_F32);
		}
		bool in_parts = false;
		if (r->op == GGML_OP_MUL_MAT && r->src[0] == wt && r->src[1] == xa) r = scaled_mm(wt, xa, [&](ggml_tensor *w, ggml_tensor *x) { return mul_mat_f32(w, x, &in_parts, sk_step_precision(p, &s)); });   /* (the product as it is, in parts where that is cheaper) */
		if (!in_parts && cuda && (wt->type == GGML_TYPE_F16 || wt->type == GGML_TYPE_BF16) && wt->ne[2] == 1 && wt->ne[3] == 1 && ggml_nrows(xa) > 16
			&& (size_t)ggml_nelements(wt) * 4 > split_bytes) {
			/* more rows than ggml-cuda's own Float16 kernels take: cuBLAS, which copies the weight to Float32 first (a 248k-row head: 5 GB next to the
			 * weights). The product in parts of the weight's rows (split_bytes as Float32 each), joined along the result's first axis */
			std::vector<ggml_tensor *> parts;
			const int64_t piece = std::max<int64_t>(1, (int64_t)(split_bytes / ((size_t)wt->ne[0] * 4)));
			for (int64_t r0 = 0; r0 < wt->ne[1]; r0 += piece) {
				ggml_tensor *pr = ggml_mul_mat(g, ggml_view_2d(g, wt, wt->ne[0], std::min(piece, wt->ne[1] - r0), wt->nb[1], (size_t)r0 * wt->nb[1]), xa);
				ggml_mul_mat_set_prec(pr, GGML_PREC_F32);
				parts.push_back(pr);
			}
			while (parts.size() > 1) {   /* (pairwise: each value copied log2(parts) times) */
				std::vector<ggml_tensor *> next;
				for (size_t q = 0; q < parts.size(); q += 2) next.push_back(q + 1 < parts.size() ? ggml_concat(g, parts[q], parts[q + 1], 0) : parts[q]);
				parts.swap(next);
			}
			r = parts[0];
		}
		if (mmq_pad) r = ggml_cont(g, ggml_view_2d(g, r, r->ne[0], r->ne[1] - mmq_pad, r->nb[1], 0));
		if (flat || mmq_pad) r = ggml_reshape_4d(g, r, r->ne[0], xne[1], xne[2], xne[3]);
		if (post) r = post_div ? ggml_div(g, r, post) : ggml_mul(g, r, post);   /* (post: one element, broadcast) */
		r = as_dt(r, dt);
		break;
	}
	case SKOP_LESS: case SKOP_EQUAL:   /* Bool as Float32 0 and 1: a < b is step(b - a) (0 for NaN; integers in Float32: exact below 2^24) */
		if (s.op == SKOP_LESS) r = ggml_step(g, binop(SKOP_SUB, O(1).t, O(0).t, ne));
		else if (s.operands[0] == s.operands[1] && is_floatish(O(0).dt))   /* x == x: x is not NaN, step(|x| + 1) (IsNan's NotEqual(x, x); round 84: 12 passes over
			                                                                   * a batched step's logits for an Argmax) */
			r = full_f32(ggml_step(g, ggml_scale_bias(g, ggml_abs(g, f32(O(0).t)), 1.0f, 1.0f)), ne);
		else {   /* a == b is 1 - step(|a - b|), and neither NaN for floats (that is 1 for NaN; step(|x| + 1) is 0 for NaN only) */
			r = ggml_scale_bias(g, ggml_step(g, ggml_abs(g, binop(SKOP_SUB, O(0).t, O(1).t, ne))), -1.0f, 1.0f);
			for (int j = 0; j < 2; j++) if (is_floatish(O(j).dt)) r = binop(SKOP_MUL, r, ggml_step(g, ggml_scale_bias(g, ggml_abs(g, f32(O(j).t)), 1.0f, 1.0f)), ne);
		}
		break;
	case SKOP_BITWISE_AND: case SKOP_BITWISE_OR: case SKOP_BITWISE_XOR: {
		if (dt != SK_BOOL) return no("bitwise operations on integers");
		ggml_tensor *ab = binop(SKOP_MUL, O(0).t, O(1).t, ne);
		r = s.op == SKOP_BITWISE_AND ? ab : s.op == SKOP_BITWISE_OR ? ggml_sub(g, binop(SKOP_ADD, O(0).t, O(1).t, ne), ab) : ggml_abs(g, binop(SKOP_SUB, O(0).t, O(1).t, ne));
		break;
	}
	case SKOP_WHERE: if (slot_reset(i)) return true; r = as_dt(select(O(0).t, O(1).t, O(2).t, ne), dt); break;
	case SKOP_POW: {   /* exp(b log|a|), negative for a negative a and an odd integer b, NaN for a negative a and a fractional b, 1 for b = 0 */
		if (!is_floatish(dt)) return no("pow() of integers");
		/* (C's pow() where an operand is infinite or NaN: (-inf)^b as inf^b with the sign of an odd integer b, b = ±inf an even integer
		 * (b clamped to 2^24: every Float32 beyond is even), x^0 = 1^y = (-1)^±inf = 1 even for NaN, else NaN in, NaN out) */
		ggml_tensor *a = full_f32(O(0).t, ne), *b = full_f32(O(1).t, ne);
		ggml_tensor *m = ggml_exp(g, ggml_mul(g, b, ggml_log(g, ggml_abs(g, a))));
		ggml_tensor *neg = ggml_step(g, ggml_neg(g, a));
		ggml_tensor *bc = ggml_clamp(g, ggml_scale(g, b, 1.0f), -16777216.0f, 16777216.0f);   /* (in place: of a copy, b is read below; round 56 clamped the input) */
		ggml_tensor *whole = ggml_scale_bias(g, ggml_step(g, ggml_abs(g, ggml_sub(g, bc, ggml_floor(g, bc)))), -1.0f, 1.0f);
		ggml_tensor *half = ggml_scale(g, bc, 0.5f);
		ggml_tensor *odd = ggml_mul(g, whole, ggml_abs(g, ggml_scale(g, ggml_sub(g, half, ggml_floor(g, half)), 2.0f)));   /* 1 for an odd integer b */
		m = ggml_mul(g, m, ggml_scale_bias(g, ggml_mul(g, neg, odd), -2.0f, 1.0f));
		ggml_tensor *finite_a = ggml_scale_bias(g, ggml_step(g, ggml_scale_bias(g, ggml_abs(g, a), 1.0f, -FLT_MAX)), -1.0f, 1.0f);
		ggml_tensor *frac = ggml_mul(g, ggml_mul(g, neg, finite_a), ggml_scale_bias(g, whole, -1.0f, 1.0f));
		m = select(frac, filled(ne, NAN), m, ne);
		ggml_tensor *b_inf = ggml_step(g, ggml_scale_bias(g, ggml_abs(g, b), 1.0f, -FLT_MAX));
		ggml_tensor *one = ggml_add(g, ggml_add(g, eq0(b), eq0(ggml_scale_bias(g, a, 1.0f, -1.0f))), ggml_mul(g, b_inf, eq0(ggml_scale_bias(g, ggml_abs(g, a), 1.0f, -1.0f))));
		r = as_dt(select(ggml_step(g, one), filled(ne, 1.0f), m, ne), dt);
		break;
	}
	case SKOP_DIM: {   /* a dimension's size: known in the program specialised to the run's shapes (SK_BACKEND_STATIC_SHAPES) */
		const sk_step &x = p->steps[s.operands[0]];
		int64_t ax = s.niv ? s.iv[0] : 0, d = ax >= 0 && ax < x.ndim ? x.dims[ax] : -1;
		if (d < 0) return no("the size of an unknown dimension");
		/* (compiler round 7) known when the plan is made: a value of the plan, written once. Until then an arange, a scale and a cast to
		 * Int32 every run (three launches on a GPU). A generated kernel takes the sizes it loops over as operands: the measurement of a
		 * kernel against its operations made them for the kernel alone (4 launches beside the kernel's one, where the model makes them
		 * once for every kernel and the operations' program is specialised to them), and the norm of the queries and the keys, which wins
		 * in the model, was declined. SKEIN_GGML_DIM_COMPUTED=1: as before */
		if (gtype(dt) == GGML_TYPE_I32 && ne[0] * ne[1] * ne[2] * ne[3] == 1 && d <= INT32_MAX && !getenv("SKEIN_GGML_DIM_COMPUTED")) {
			ggml_tensor *&k = dim_consts[d];
			if (!k) {
				const int32_t dv = (int32_t)d;
				const int64_t one[4] = { 1, 1, 1, 1 };
				HostBytes hb(4);
				memcpy(hb.data(), &dv, 4);
				k = host_weight(GGML_TYPE_I32, one, std::move(hb));
			}
			r = k;
			break;
		}
		r = as_dt(filled(ne, (float)d), dt);
		break;
	}
	case SKOP_FULL: {
		for (int a = 0; a < nd; a++) if (s.iv[a] < 0) return no("full() of a dynamic shape");
		double c = is_floatish(dt) || dt == SK_FLOAT64 ? s.fv : (double)s.iv[nd];
		if (gtype(dt) == GGML_TYPE_I32 && std::fabs(c) > 16777216.0 && c >= -2147483648.0 && c <= 2147483647.0) {   /* an integer past Float32's (2^24):
			* made on the host, as Int32 (round 72: full(Int32's largest), a keyed min's identity, computed in Float32 was 2^31, which ggml-cpu's
			* cast made -2^31) */
			int32_t iv = (int32_t)s.iv[nd];
			int64_t n = ne[0] * ne[1] * ne[2] * ne[3];
			r = host_weight(GGML_TYPE_I32, ne, HostFill([iv, n](uint8_t *d) { for (int64_t q = 0; q < n; q++) ((int32_t *)d)[q] = iv; }));
			break;
		}
		r = as_dt(filled(ne, once(c, dt)), dt);
		break;
	}
	case SKOP_PAD: {   /* ggml's zero padding, plus the value times the padding (ones padded with zeros, from 1) */
		int pw[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
		for (int a = 0; a < nd; a++) {
			if (s.iv[2 * a] < 0 || s.iv[2 * a + 1] < 0) return no("pad() with negative widths");
			if (nd > 4 && a <= nd - 4) continue;   /* (merged axes: no widths, five_ok()) */
			pw[2 * (nd - 1 - a)] = (int)s.iv[2 * a]; pw[2 * (nd - 1 - a) + 1] = (int)s.iv[2 * a + 1];
		}
		ggml_tensor *x = f32(cont(O(0).t));
		/* (ggml-metal pads only at the end: there, all of it at the end, then rolled forward by the leading widths) */
		auto pad = [&](ggml_tensor *t) {
			if (ggml_tensor *q = runs(ggml_pad_ext(g, t, pw[0], pw[1], pw[2], pw[3], pw[4], pw[5], pw[6], pw[7]))) return q;
			ggml_tensor *q = ggml_pad_ext(g, t, 0, pw[0] + pw[1], 0, pw[2] + pw[3], 0, pw[4] + pw[5], 0, pw[6] + pw[7]);
			/* (ggml_roll asserts each shift below its dimension: a roll by the whole dimension is none, so each modulo it; an empty tensor has
			 * nothing to roll. A zero-size axis padded only in front rolled by its whole length and aborted, round 46) */
			if (!ggml_nelements(q)) return q;
			int sh[4];
			for (int k = 0; k < 4; k++) sh[k] = (int)(pw[2 * k] % q->ne[k]);
			return sh[0] || sh[1] || sh[2] || sh[3] ? ggml_roll(g, q, sh[0], sh[1], sh[2], sh[3]) : q;
		};
		r = pad(x);
		double c = is_floatish(dt) ? s.fv : (double)s.iv[2 * nd];
		c = once(c, dt);
		if (c != 0) {
			int64_t xne[4] = { x->ne[0], x->ne[1], x->ne[2], x->ne[3] };
			ggml_tensor *in_ = pad(filled(xne, 1.0f));
			int64_t rne[4] = { r->ne[0], r->ne[1], r->ne[2], r->ne[3] };
			/* (an infinite value by selection: its product with the zeros of the inside is NaN) */
			r = std::isfinite(c) ? ggml_add(g, r, ggml_scale_bias(g, in_, -(float)c, (float)c)) : select(in_, r, filled(rne, (float)c), rne);
		}
		r = as_dt(r, dt);
		break;
	}
	case SKOP_MAX: {   /* the reduced axes innermost, then the largest of each row: its index (argmax), the value at it (exact) */
		const sk_step &x = p->steps[s.operands[0]];
		bool red[SK_MAX_NDIM] = {};
		int xn = x.ndim;
		if (s.iv[1]) for (int a = 0; a < xn; a++) red[a] = true;
		else for (uint32_t k = 2; k < s.niv; k++) red[s.iv[k]] = true;
		int64_t axes[SK_MAX_NDIM] = { 0, 1, 2, 3 }; int na = 0, kept = 1, n = 1;
		for (int a = 0; a < xn; a++) if (!red[a]) axes[na++] = a;
		for (int a = 0; a < xn; a++) if (red[a]) axes[na++] = a;
		for (int a = 0; a < xn; a++) { if (red[a]) n *= x.dims[a]; else kept *= x.dims[a]; }
		ggml_tensor *t = ggml_reshape_2d(g, cont(permute(*this, f32(O(0).t), xn, axes, x.dims)), n, kept);
		ggml_tensor *at_ = argmax0(g, t);   /* [kept] I32 */
		r = get_rows(g, ggml_reshape_3d(g, t, 1, n, kept), ggml_reshape_2d(g, at_, 1, kept));   /* [1, 1, kept] */
		if (!no_nan(s.operands[0])) {   /* a row with NaN: NaN, as the reference's max (ggml's argmax passes over NaN) */
			int64_t nk[4] = { 1, kept, 1, 1 };
			r = select(ggml_step(g, ggml_sum_rows(g, nan01(t))), filled(nk, NAN), ggml_reshape_2d(g, r, 1, kept), nk);
		}
		r = as_dt(shaped(r, ne), dt);
		break;
	}
	case SKOP_UPDATE_SLICE: {
		const sk_step &x = p->steps[s.operands[0]], &vs = p->steps[s.operands[1]];
		int dyn = -1;
		for (int a = 0; a < nd; a++) if (s.iv[2 * a + 1]) { if (dyn >= 0) return no("update_slice() with dynamic starts on two axes"); dyn = a; }
		ggml_tensor *xt = f32(O(0).t), *vt = f32(cont(O(1).t));
		if (dyn >= 0) {   /* the rows start .. start + n - 1 of that axis written by set_rows into a copy; the other axes whole */
			for (int a = 0; a < nd; a++) if (a != dyn && (s.iv[2 * a] != 0 || vs.dims[a] != x.dims[a])) return no("update_slice() with a dynamic start and another axis cut");
			int k = nd - 1 - dyn;
			int64_t nek[4], nev[4];
			ggml_tensor *m = outer(xt, k, nek), *vm = outer(vt, k, nev);
			r = outer_back(ggml_set_rows(g, m, vm, run_of(O((uint32_t)s.iv[2 * dyn + 1]).t, vs.dims[dyn], x.dims[dyn], false, "update_slice")), k, nek);
		} else {   /* a copy of x with the values set at the offset (ggml_set: x's strides) */
			ggml_tensor *xc = ggml_cont(g, xt);
			size_t off = 0;
			for (int a = std::max(0, nd - 4); a < nd; a++) off += (size_t)s.iv[2 * a] * xc->nb[nd - 1 - a];   /* (more than 4: the merged axes from 0, five_ok()) */
			int64_t vne[4];
			if (!ne_of(vs, vne)) return false;
			vt = ggml_reshape_4d(g, vt, vne[0], vne[1], vne[2], vne[3]);
			r = runs(ggml_set(g, xc, vt, xc->nb[1], xc->nb[2], xc->nb[3], off));
			if (!r) {   /* (x with the slice cleared, then the values added there) */
				ggml_tensor *cut = ggml_acc(g, filled(ne, 0.0f), ggml_view_4d(g, xc, vne[0], vne[1], vne[2], vne[3], xc->nb[1], xc->nb[2], xc->nb[3], off), xc->nb[1], xc->nb[2], xc->nb[3], off);
				r = ggml_acc(g, ggml_sub(g, xc, cut), vt, xc->nb[1], xc->nb[2], xc->nb[3], off);
			}
		}
		r = as_dt(r, dt);
		break;
	}
	case SKOP_SCATTER_ADD: case SKOP_SCATTER_MAX: case SKOP_SCATTER_MIN: {   /* add: x plus get_rows_back of the updates (along the axis, as the outermost of
		                                                                          * matrices [rest, M]); the indices flattened. max, min: the plugin's own */
		const sk_step &ix = p->steps[s.operands[1]], &xs = p->steps[s.operands[0]];
		if (O(1).t->type != GGML_TYPE_I32) return no("%s() with indices other than I32", s.op_name);
		if (nd > 4) return no("%s() of more than 4 dimensions", s.op_name);
		bool iq = s.op != SKOP_SCATTER_ADD && held(dt) == SK_INT32;   /* (max, min of integers: on their held Int32, exact) */
		if (s.op != SKOP_SCATTER_ADD && (dt == SK_INT64 || dt == SK_UINT64 || dt == SK_UINT32)) return no("%s() of %s (held as Int32: not exact)", s.op_name, sk_dtype_name((sk_dtype)dt));
		int k = nd - 1 - (int)s.iv[0];
		int64_t nek[4], neu[4], nu[4] = { 1, 1, 1, 1 }, nidx = 1;
		for (int a = 0; a < ix.ndim; a++) nidx *= ix.dims[a];
		for (int a = 0; a < nd; a++) nu[nd - 1 - a] = a == s.iv[0] ? nidx : xs.dims[a];   /* (the updates with the indices' axes as one) */
		ggml_tensor *u = ggml_reshape_4d(g, cont(iq ? O(2).t : f32(O(2).t)), nu[0], nu[1], nu[2], nu[3]);
		ggml_tensor *m = outer(iq ? O(0).t : f32(O(0).t), k, nek), *um = outer(u, k, neu);
		ggml_tensor *ri = rows_index(s.operands[1], O(1).t, p->steps[s.operands[0]].dims[s.iv[0]], s.op_name);   /* (negative indices count from the end) */
		ggml_tensor *sum;
		if (s.op != SKOP_SCATTER_ADD) {
			ggml_tensor *args[3] = { m, cont(um), cont(ri) };
			pl->own_ops = true;
			sum = ggml_custom_4d(g, iq ? GGML_TYPE_I32 : GGML_TYPE_F32, m->ne[0], m->ne[1], 1, 1, args, 3, own_op_cpu, 1, s.op == SKOP_SCATTER_MAX ? &scatter_max_own : &scatter_min_own);
		}
#ifdef SKEIN_GGML_CUDA_KERNELS
		else if (cuda && p->deterministic <= 0) {   /* (widen round 5) the plugin's kernel: ggml-cuda's GET_ROWS_BACK runs a thread per column over every
			                                          * index (an embedding table's gradient, 4096 rows into 49152: 93 ms of a 0.8 s training step) */
			/* (compiler 4) into zeros (take()'s gradient, an embedding table's: scatter_add into zeros): the result set to 0, not the zeros made,
			 * converted to x's dtype and back, laid out and copied in (Qwen3-0.6B's 151936 x 1024 table: an arange, a scale, two conversions, a
			 * copy and the kernel's own copy, 7 ms of a step; torch's embedding_dense_backward zeroes its result) */
			int32_t z = s.operands[0];
			while (p->steps[z].kind == SK_STEP_OP && (p->steps[z].op == SKOP_CAST || p->steps[z].op == SKOP_RESHAPE || p->steps[z].op == SKOP_CONTIGUOUS
			       || p->steps[z].op == SKOP_PERMUTE_DIMS || p->steps[z].op == SKOP_BROADCAST_TO)) z = p->steps[z].operands[0];
			const bool zero = p->steps[z].kind == SK_STEP_OP && p->steps[z].op == SKOP_FULL && is_floatish(p->steps[z].dtype) && p->steps[z].fv == 0.0 && !std::signbit(p->steps[z].fv);
			const int64_t one[4] = { 1, 1, 1, 1 };
			ggml_tensor *args[3] = { zero ? filled(one, 0.0f) : cont(m), cont(um), cont(ri) };
			pl->own_ops = true;
			sum = ggml_custom_4d(g, GGML_TYPE_F32, m->ne[0], m->ne[1], 1, 1, args, 3, own_op_cpu, 1, zero ? &scatter_rows_zero_own : &scatter_rows_own);
		}
#endif
		else if (ggml_tensor *gb = runs(ggml_get_rows_back(g, um, ri, m))) sum = ggml_add(g, m, gb);
		else {   /* a device without GET_ROWS_BACK (ggml-metal): the plugin sums the rows itself, on the host, as ggml-cpu's kernel does (scatter_add_own) */
			ggml_tensor *args[3] = { m, cont(um), cont(ri) };
			pl->own_ops = true;
			sum = ggml_custom_4d(g, GGML_TYPE_F32, m->ne[0], m->ne[1], 1, 1, args, 3, own_op_cpu, 1, &scatter_add_own);
		}
		r = as_dt(outer_back(sum, k, nek), dt);
		break;
	}
	case SKOP_TOPK_VALUES: case SKOP_TOPK_INDICES: {   /* ggml's argsort (descending) of a row: the order of equal values (and of NaN) is ggml's, not the lower index first */
		if (moe_router(i)) return true;
		const sk_step &x = p->steps[s.operands[0]];
		int64_t k = s.iv[0], ax = s.iv[1];
		if (ax < 0) ax += x.ndim;
		if (x.ndim > 4 || ax < 0 || ax >= x.ndim) return no("topk() of 5 dimensions or of an axis out of range");
		if (s.op == SKOP_TOPK_INDICES && k == 1 && s.iv[2] && ax == x.ndim - 1 && x.dims[ax] > 0) {   /* (round 98) the largest of a product with a vocabulary-sized dense weight: Tr::quant_head() */
			int64_t len = x.dims[ax], rows = 1;
			for (int a = 0; a < ax; a++) rows *= x.dims[a];
			if (ggml_tensor *res3 = rows > 0 ? quant_head(s.operands[0], len, rows, (int32_t)i) : nullptr) {
				ggml_tensor *a0 = ggml_cont(g, ggml_view_1d(g, res3, rows, 0));   /* (len for a row with a NaN: flagged as below, and kept within the row for what reads it in the graph) */
				if (!no_nan(s.operands[0]))
					bad.push_back({ ggml_sum(g, ggml_step(g, ggml_scale_bias(g, a0, 1.0f, 0.5f - (float)len))), "topk(): NaN in what it orders (ggml's sort cannot place it; the reference orders it the largest)", true });
				r = ggml_reshape_2d(g, ggml_cast(g, ggml_clamp(g, ggml_cont(g, a0), 0.0f, (float)(len - 1)), GGML_TYPE_I32), 1, rows);
				dt = SK_INT32;
				break;
			}
		}
		/* another axis than the last: moved last, and the result back; the smallest: the largest of -x */
		int64_t perm[4], inv[4];
		for (int a = 0, j = 0; a < x.ndim; a++) if (a != ax) perm[j++] = a;
		perm[x.ndim - 1] = ax;
		for (int a = 0; a < x.ndim; a++) inv[perm[a]] = a;
		std::pair<ggml_tensor *, ggml_tensor *> &memo = topk_sorted[{ s.operands[0], k, ax, s.iv[2] }];
		ggml_tensor *xf = memo.first;
		if (!xf) {
			xf = f32(cont(O(0).t));
			if (ax != x.ndim - 1) xf = cont(permute(*this, xf, x.ndim, perm));
		}
		int64_t len = xf->ne[0], rows = ggml_nelements(xf) / len;
		ggml_tensor *key = ggml_reshape_2d(g, xf, len, rows);
		if (is_floatish(x.dtype) && !check && !no_nan(s.operands[0]) && topk_flagged.insert(s.operands[0]).second)   /* NaN: the reference orders it the largest, ggml's sort cannot (its
			* comparisons pass over it); counted in the graph and an error after the run, as an index out of range. (Round 56 put NaN in place with
			* two selects over the row: 10% of a 27B decode step, whose sampler sorts the vocabulary, round 57) */
			bad.push_back({ ggml_sum(g, nan01(key)), "topk(): NaN in what it orders (ggml's sort cannot place it; the reference orders it the largest)", true });
		ggml_tensor *idx = memo.second ? memo.second : ggml_cont(g, ggml_argsort_top_k(g, s.iv[2] ? key : ggml_neg(g, key), (int)k));   /* I32 [k, rows] */
		memo = { xf, idx };
		if (s.op == SKOP_TOPK_INDICES) r = idx;
		else if (cuda && !check && own_kernels) {   /* (round 96: an own gather, not get_rows over rows of one value; archs round 6: only where the plugin has its kernels: built without them, ggml's get_rows) */
			ggml_tensor *args[2] = { ggml_reshape_2d(g, xf, len, rows), idx };
			r = as_dt(ggml_custom_4d(g, GGML_TYPE_F32, 1, k, rows, 1, args, 2, own_op_cpu, 1, &gather_own), dt);
			pl->own_ops = true;
		} else r = as_dt(get_rows(g, ggml_reshape_3d(g, xf, 1, len, rows), idx), dt);   /* (per row its own indices: [1, k, rows]) */
		if (s.op == SKOP_TOPK_INDICES) dt = SK_INT32;
		if (ax != x.ndim - 1) {
			int64_t pne[4] = { k, 1, 1, 1 };
			for (int a = 0; a < x.ndim - 1; a++) pne[x.ndim - 1 - a] = x.dims[perm[a]];
			r = permute(*this, ggml_reshape_4d(g, cont(r), pne[0], pne[1], pne[2], pne[3]), x.ndim, inv);
		}
		break;
	}
	case SKOP_TAKE: {
		const sk_step &x = p->steps[s.operands[0]], &ix = p->steps[s.operands[1]];
		if (s.iv[0] == 0 && !lookup.empty() && lookup[s.operands[0]] && ix.ndim >= 1 && ix.ndim <= 3 && !SK_DTYPE_IS_QUANT(dt)) {   /* (round 96) rows of a table read in host memory */
			const int32_t tk = lookup[s.operands[0]] == 2 ? p->steps[s.operands[0]].operands[0] : s.operands[0];
			ggml_tensor *tab = mapped(tk);
			if (tab) {
				ggml_tensor *ixt = O(1).t;
				if (ixt->type == GGML_TYPE_F32 && (O(1).dt == SK_INT32 || O(1).dt == SK_INT64)) ixt = ggml_cast(g, ixt, GGML_TYPE_I32);
				r = as_dt(shaped(ggml_get_rows(g, tab, rows_index(s.operands[1], ixt, p->steps[tk].dims[0])), ne), dt);
				break;
			}
		}
		{   /* an axis past 2^24 (a flattened tensor's elements): ggml computes integers in Float32, its indices (computed in the graph, or an input's
			 * with the wrap of negative ones) may be rounded; only a captured tensor's, read when the plan is made, are exact (round 72). Decided
			 * from the step alone, as the placement asks of each step */
			int64_t ax = s.iv[0] < 0 ? s.iv[0] + x.ndim : s.iv[0];
			int32_t k = s.operands[1];
			for (int hop = 0; hop < 8 && p->steps[k].kind == SK_STEP_OP; hop++) {   /* (a captured tensor reshaped or cast between integers: as it is) */
				const sk_step &q = p->steps[k];
				if (q.noperands < 1 || q.operands[0] < 0) break;   /* (0.1.0-beta2: an arange or a full of no operands; read past the list, a crash) */
				int src = p->steps[q.operands[0]].dtype;
				if (q.op != SKOP_RESHAPE && q.op != SKOP_CONTIGUOUS && q.op != SKOP_BROADCAST_TO && !(q.op == SKOP_CAST && !is_floatish(src) && src != SK_FLOAT64 && src != SK_BOOL)) break;
				k = q.operands[0];
			}
			if (ax >= 0 && ax < x.ndim && x.dims[ax] > (int64_t(1) << 24) && p->steps[k].kind != SK_STEP_PARAM)
				return no("take() along an axis of %lld at indices other than a captured tensor's (ggml computes integers in Float32: exact to 2^24)", (long long)x.dims[ax]);
		}
		if (O(1).t->type == GGML_TYPE_F32 && (O(1).dt == SK_INT32 || O(1).dt == SK_INT64)) O(1).t = ggml_cast(g, O(1).t, GGML_TYPE_I32);   /* (an integer scalar, held in Float32) */
		if (s.iv[0] >= 0 && s.iv[0] < x.ndim && x.dims[s.iv[0]] == 1 && ix.ndim == 1 && ix.dims[0] == 1 && !SK_DTYPE_IS_QUANT(dt)) {   /* one index along an axis of one: the only valid
			                                                                                                                         * index is 0, the result x itself (the last token of a decode step) */
			if (host_scalar(s.operands[1])) { if (guarded_one.insert(expr_key(s.operands[1])).second) pl->scalar_checks.push_back({ s.operands[1], -1, 0, "take", 1 }); }   /* (round 96: on the host) */
			else
			if (!(p->steps[s.operands[1]].kind == SK_STEP_OP && p->steps[s.operands[1]].op == SKOP_TOPK_INDICES) && guarded_one.insert(expr_key(s.operands[1])).second)   /* (once per index: round 85,
				                                                                                                                                    * 37 of the same a slot decode step) */
				guard(f32(cont(O(1).t)), -1.0, 0.0, "take(): an index computed in the graph is out of range for an axis of 1");   /* (0 or -1: else an error after the run) */
			r = as_dt(shaped(cont(O(0).t), ne), dt);
			break;
		}
		if ((s.iv[0] != 0 || x.ndim < 2) && x.ndim <= 4 && !SK_DTYPE_IS_QUANT(dt) && O(1).t->type == GGML_TYPE_I32) {   /* along another axis, or of a vector: rows of the
			                                                                                                         * matrix [rest, M] of that axis, at the indices
			                                                                                                         * flattened; their shape in place of the axis */
			int k = x.ndim - 1 - (int)s.iv[0];
			int64_t nek[4];
			ggml_tensor *m = outer(f32(O(0).t), k, nek);
			r = as_dt(shaped(outer_back(get_rows(g, m, rows_index(s.operands[1], O(1).t, x.dims[s.iv[0]])), k, nek), ne), dt);
			break;
		}
		if (s.iv[0] != 0 || x.ndim < 2 || ix.ndim > 2) return no("take() other than along the first axis");
		if (x.kind == SK_STEP_INPUT && ix.ndim == 1 && host_readable(p, s.operands[1]) && !SK_DTYPE_IS_QUANT(dt) && ggml_is_contiguous(O(0).t) && O(0).t->view_offs == 0) {
			/* rows of an input (a slot pool's states) at indices read on the host: a view of each row, its offset set before each run (SlotView); no copy
			 * for one row (ggml-cuda's get_rows of rows this long runs at a few GB/s). Each view in its final shape: a reshape of a view keeps the offset
			 * the view had when the reshape was made */
			ggml_tensor *src = O(0).t;
			int64_t rowlen = ggml_nelements(src) / x.dims[0], B = ix.dims[0];
			size_t es = ggml_element_size(src), rb = (size_t)rowlen * es;
			auto row = [&](int64_t b, ggml_tensor *vw) { SlotView sv; sv.view = vw; sv.slot_step = s.operands[1]; sv.b = b; sv.stride = rb; pl->slot_views.push_back(sv); return vw; };
			if (B == 1) r = row(0, ggml_view_4d(g, src, ne[0], ne[1], ne[2], ne[3], (size_t)ne[0] * es, (size_t)(ne[0] * ne[1]) * es, (size_t)(ne[0] * ne[1] * ne[2]) * es, 0));
			else {   /* B rows: one get_rows of whole rows (ggml-cuda's vectorised kernel copies them at the memory's speed; a concat per row copied B^2 / 2 rows) */
				ggml_tensor *ix = O(1).t->type == GGML_TYPE_I32 ? cont(O(1).t) : ggml_cast(g, O(1).t, GGML_TYPE_I32);
				r = runs(get_rows(g, ggml_reshape_2d(g, src, rowlen, x.dims[0]), rows_index(s.operands[1], ix, x.dims[0])));   /* (negative: from the end) */
				if (!r) return no("take(): ggml's GET_ROWS does not run rows of %s here", ggml_type_name(src->type));
				pl->slot_checks.push_back({ s.operands[1], x.dims[0] });
			}
			(void)rb;
			r = as_dt(B == 1 ? r : shaped(r, ne), dt);
			break;
		}
		ggml_tensor *idx = O(1).t, *src = cont(O(0).t);
		if (idx->type != GGML_TYPE_I32) return no("take() with indices of type %s", ggml_type_name(idx->type));
		int64_t rowlen = ggml_nelements(src) / x.dims[0];
		ggml_tensor *src2 = src->ne[1] == x.dims[0] && x.ndim == 2 ? src : ggml_reshape_2d(g, src, rowlen, x.dims[0]);   /* whole rows (of blocks, for a block-quantised one: a mixture's experts) */
		r = get_rows(g, src2, rows_index(s.operands[1], idx, x.dims[0]));
		if (SK_DTYPE_IS_QUANT(dt)) { v[i] = { shaped(r, ne), SK_FLOAT32 }; return true; }   /* ggml dequantises the rows (to_float): the cast that reads them is then an ordinary one */
		r = as_dt(shaped(r, ne), dt);
		break;
	}
	default:
		return no("%s is not translated", s.op_name ? s.op_name : "an operation");
	}
made:
	if (!r) return no("%s", s.op_name);
	if (r->ne[0] != ne[0] || r->ne[1] != ne[1] || r->ne[2] != ne[2] || r->ne[3] != ne[3]) r = shaped(r, ne);
	/* integers narrower than Int32 (held as Int32, computed in Float32): the arithmetic that can leave their range wrapped into it, as the
	 * reference's (and C's) do: x - 2^w floor((x - lo) / 2^w) */
	int wbits = dt == SK_INT8 || dt == SK_UINT8 ? 8 : dt == SK_INT16 || dt == SK_UINT16 ? 16 : dt == SK_INT4 || dt == SK_UINT4 ? 4 : dt == SK_INT2 || dt == SK_UINT2 ? 2 : 0;
	if (wbits && s.kind == SK_STEP_OP)
		switch (s.op) {
		case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_NEG: case SKOP_FLOOR_DIVIDE: case SKOP_SUM: case SKOP_PROD: case SKOP_MATMUL:
		case SKOP_POW: case SKOP_BITWISE_LEFT_SHIFT: {
			float w = (float)(1 << wbits), lo = dt == SK_UINT8 || dt == SK_UINT16 || dt == SK_UINT4 || dt == SK_UINT2 ? 0.0f : -w / 2;
			ggml_tensor *f = f32(r);
			r = as_dt(ggml_sub(g, f, ggml_scale(g, ggml_floor(g, ggml_scale_bias(g, f, 1.0f / w, -lo / w)), w)), dt);
			break;
		}
		default: break;
		}
	v[i] = { r, dt };
	return true;
}

/* ---- the named operations it claims ---- */

const sk_attr *attr(const sk_step &s, const char *n) { for (uint32_t k = 0; k < s.nattrs; k++) if (!strcmp(s.attrs[k].name, n)) return &s.attrs[k]; return nullptr; }
double attr_f(const sk_step &s, const char *n, double d) { const sk_attr *a = attr(s, n); return !a ? d : a->kind == SK_ATTR_FLOAT ? a->u.f : a->kind == SK_ATTR_INT ? (double)a->u.i : d; }
int64_t attr_i(const sk_step &s, const char *n, int64_t d) { const sk_attr *a = attr(s, n); return !a ? d : a->kind == SK_ATTR_BOOL ? a->u.b : a->kind == SK_ATTR_INT ? a->u.i : d; }

/* a small integer value read on the host before a run: an input of the program, or inputs concatenated (the calls of a coalesced run) */
bool host_readable(const sk_program *p, int32_t k)
{
	const sk_step &s = p->steps[k];
	if (s.kind == SK_STEP_INPUT) return true;
	if (s.kind != SK_STEP_OP || s.op != SKOP_CONCAT || s.ndim != 1) return false;
	for (uint32_t j = 0; j < s.noperands; j++) if (p->steps[s.operands[j]].kind != SK_STEP_INPUT) return false;
	return true;
}

/* the head dimensions of ggml-cuda's flash attention (a claim holds for every device: the others' kernels take these too); other sizes run as the decomposition */
bool fa_head(int64_t d) { return d == 40 || d == 64 || d == 72 || d == 80 || d == 96 || d == 112 || d == 128 || d == 192 || d == 256 || d == 320 || d == 512 || d == 576; }

std::vector<int> preferred_devs();
GenKernel *gen_kernel_get(const sk_step &s, int d, const std::vector<int32_t> &held, std::string &why);
/* (compiler round 1) the dtypes the plugin holds a generated kernel's operands and results in (skein_plugin.h: sk_kernel_target.held): a scalar in
 * Float32, Bool in Float32, the integers in Int32 (held()) */
int held_of_step(const sk_step &x) { return x.kind == SK_STEP_OP && x.op == SKOP_CONSTANT ? SK_FLOAT32 : x.dtype == SK_BOOL ? SK_FLOAT32 : held(x.dtype); }
const sk_attr *attr(const sk_step &s, const char *n);

/* whether generated kernels run on device d (-1: the program names none) as things are; else why (sk_backend.runs_kernels, and the first thing
 * claims() asks of a kernel) */
bool kernels_on_device(int d, char *why, size_t n)
{
#define NOK(...) do { if (why && n) snprintf(why, n, __VA_ARGS__); return false; } while (0)
	if (d < 0) NOK("a generated kernel runs as its decomposition where the program names no device");
	if (!devs[d].cuda && !devs[d].vulkan) NOK("a generated kernel runs as its decomposition on %s (generated kernels run on ggml-cuda and ggml-vulkan so far)", devs[d].name.c_str());
	if (devs[d].cuda && !own_kernels) NOK("a generated kernel: the plugin was built without its CUDA kernels");
	if (devs[d].vulkan && !vk_kernels) NOK("a generated kernel: the plugin was built without its Vulkan kernels");
	if (devs[d].vulkan && !vulkan_kernels_wanted()) NOK("generated kernels on Vulkan are off; SKEIN_VULKAN_KERNELS=1 turns them on (each one splits ggml-vulkan's graph: slower than its own operations today)");
#undef NOK
	return true;
}

/* (compiler 4, item 1+4) the recurrent state operand j of step i over a flat token batch as the plugin's slot kernels take it: take(pool, slots) (or
 * where(c, fill, it), slot_reset's), the pool an input, the new state (result 1) written back by set_rows(pool, slots, it), a result of the program;
 * the slots read on the host, and every device ggml-cuda (the kernels' only home: the varlen form has no other lowering) */
static bool varlen_pooled(const sk_program *p, uint32_t i, int j, char *why, size_t n)
{
#define NOC(...) do { if (why && n) snprintf(why, n, __VA_ARGS__); return false; } while (0)
	const sk_step &s = p->steps[i];
	auto is = [&](int32_t k, int op) { return p->steps[k].kind == SK_STEP_OP && p->steps[k].op == op; };
#ifdef SKEIN_GGML_CUDA_KERNELS
	/* the device the program is asked about (core asks per device: compiler round 1); a program that names none, every device. (Every device
	 * alone was never ggml-cuda: ggml-cpu is always one, so the flat batch's convolution and gated delta rule were decomposed on ggml-cuda) */
	if (const int d = p->device ? dev_by_name(p->device) : -1; d >= 0) { if (!devs[d].cuda) NOC("%s over a flat token batch on %s: the decomposition (the plugin's kernels for it are ggml-cuda's)", s.op_name ? s.op_name : "?", devs[d].name.c_str()); }
	else for (const Dev &d : devs) if (!d.cuda) NOC("%s over a flat token batch on %s: the decomposition (the plugin's kernels for it are ggml-cuda's)", s.op_name ? s.op_name : "?", d.name.c_str());
#else
	NOC("%s over a flat token batch: the decomposition (the plugin is built without its CUDA kernels)", s.op_name ? s.op_name : "?");
#endif
	int32_t tk = s.operands[j];
	/* (a sequence that starts in its slot: where(positions == 0, 0, take(pool, slots)), which slot_reset makes the take, its rows zeroed before the
	 * run; the slot kernels read the pool as it is, so no other where) */
	if (is(tk, SKOP_WHERE)) { if (!reset_form(p, (uint32_t)tk, nullptr)) NOC("%s over a flat token batch: its state a where() that is not a slot's reset", s.op_name); tk = p->steps[tk].operands[2]; }
	if (!is(tk, SKOP_TAKE) || p->steps[tk].iv[0] != 0) NOC("%s over a flat token batch: its state not taken from a slot pool", s.op_name);
	const int32_t pool = p->steps[tk].operands[0], slots = p->steps[tk].operands[1];
	if (p->steps[pool].kind != SK_STEP_INPUT || !host_readable(p, slots)) NOC("%s over a flat token batch: the pool must be an input and the slots read on the host", s.op_name);
	for (uint32_t r = i + 1; r < p->nsteps; r++) {
		const sk_step &rs = p->steps[r];
		if (!is((int32_t)r, SKOP_RESULT) || rs.operands[0] != (int32_t)i || rs.iv[0] != 1) continue;
		for (uint32_t q = r + 1; q < p->nsteps; q++) {
			const sk_step &w = p->steps[q];
			if (!is((int32_t)q, SKOP_SET_ROWS) || w.operands[0] != pool || w.operands[1] != slots || w.operands[2] != (int32_t)r) continue;
			for (uint32_t o = 0; o < p->noutputs; o++) if (p->outputs[o] == (int32_t)q) return true;
		}
	}
	NOC("%s over a flat token batch: its new state not written back into its pool by a result of the program", s.op_name);
#undef NOC
}

bool claims_step(const sk_program *p, uint32_t i, char *why, size_t n)
{
	const sk_step &s = p->steps[i];
#define NOC(...) do { if (why && n) snprintf(why, n, __VA_ARGS__); return false; } while (0)
	if (s.op == SKOP_EXTERNAL && s.name && !strcmp(s.name, "skein.kernel")) {   /* (compiler round 1) a generated kernel: where it can be launched */
		/* (compiler round 2) on the device the program is for; a program that names none may be planned on another than the first preferred
		 * (gpt-oss through Generator: claimed for ggml-cuda, planned on ggml-cpu): its kernels run as their decompositions */
		int d = p->device ? dev_by_name(p->device) : -1;
		if (!kernels_on_device(d, why, n)) return false;
		if (s.noperands >= GGML_MAX_SRC) NOC("a generated kernel of %u operands runs as its decomposition (an own node takes %d)", s.noperands, GGML_MAX_SRC - 1);   /* (ggml_custom_4d: n_args < GGML_MAX_SRC) */
		const sk_attr *od = attr(s, "out_dtypes");
		if (!od || od->kind != SK_ATTR_INTS) NOC("a generated kernel without its results' dtypes");
		/* (compiler round 6) several results: a result's node reads the kernel's operands and the kernel's node (gen_holder_own) */
		if (od->u.ints.count > 1 && s.noperands + 1 >= GGML_MAX_SRC) NOC("a generated kernel of %u operands and %zu results runs as its decomposition (an own node takes %d sources)", s.noperands, (size_t)od->u.ints.count, GGML_MAX_SRC - 1);
		for (size_t k = 0; k < od->u.ints.count; k++) {   /* (Tr::gen_kernel: each result a node of its own type) */
			ggml_type ak = gtype(od->u.ints.data[k] == SK_BOOL ? SK_FLOAT32 : held((int)od->u.ints.data[k]));
			if (ggml_blck_size(ak) != 1) NOC("a generated kernel with a result held in blocks");
		}
		std::vector<int32_t> hv;
		for (uint32_t j = 0; j < s.noperands; j++) {   /* (an operand held in blocks (a widened block-quantised weight): Tr::gen_kernel reads none) */
			const sk_step &o = p->steps[s.operands[j]];
			if (o.kind == SK_STEP_OP && o.op == SKOP_CAST && o.noperands && SK_DTYPE_IS_QUANT(p->steps[o.operands[0]].dtype)) NOC("a generated kernel's operand %u is a block-quantised value widened (held in its blocks)", j);
			hv.push_back(held_of_step(o));
		}
		for (size_t k = 0; k < od->u.ints.count; k++) hv.push_back(od->u.ints.data[k] == SK_BOOL ? SK_FLOAT32 : held((int)od->u.ints.data[k]));
		std::string w;
		if (!gen_kernel_get(s, d, hv, w)) NOC("a generated kernel: %s", w.c_str());
		/* (compiler round 2) the sizes of the program as it runs, where known: those the kernel was made for */
		auto nel = [](const sk_step &x) -> int64_t { if (x.ndim < 0) return -1; int64_t n = 1; for (int a = 0; a < x.ndim; a++) { if (x.dims[a] < 0) return -1; n *= x.dims[a]; } return n; };
		std::vector<int64_t> rn(od->u.ints.count, -1), on;
		for (uint32_t j = 0; j < s.noperands; j++) on.push_back(nel(p->steps[s.operands[j]]));
		for (uint32_t j = i + 1; j < p->nsteps; j++) {
			const sk_step &rs = p->steps[j];
			if (rs.kind == SK_STEP_OP && rs.op == SKOP_RESULT && rs.noperands && rs.operands[0] == (int32_t)i && rs.niv && (size_t)rs.iv[0] < rn.size()) rn[(size_t)rs.iv[0]] = nel(rs);
		}
		if (gen_rows(s, rn, on, w) < 0) NOC("%s", w.c_str());
		return true;
	}
	auto dim = [&](int32_t slot, int a) { const sk_step &x = p->steps[slot]; return a < x.ndim ? x.dims[a] : -1; };
	if ((s.op == SKOP_ATTENTION || s.op == SKOP_ATTENTION_KV || s.op == SKOP_ATTENTION_GRAD) && !p->fused_kernels)
		NOC("%s: fused kernels off (prefer 'accuracy'): ggml's flash attention is not used", s.op_name);
	if ((s.op == SKOP_ATTENTION || s.op == SKOP_ATTENTION_KV || s.op == SKOP_ATTENTION_GRAD) && p->steps[s.operands[0]].dtype == SK_FLOAT32
		&& sk_step_precision(p, &s) == SK_PRECISION_HIGHEST)   /* (ggml's flash attention stages K and V as Float16: 'high' at most; the decomposition's products are Float32 on ggml-cpu) */
		NOC("%s of Float32 values at matmul precision 'highest': ggml's flash attention has Float16 keys and values", s.op_name);
	if (s.op == SKOP_EXTERNAL) {   /* (tp round 3) a collective of a tensor-parallel group: ggml-cuda (the plugin's kernel) and ggml-cpu */
		if (s.name && !strcmp(s.name, "skein.tp_collective")) return true;
		NOC("the external node %s", s.name ? s.name : "?");
	}
	switch (s.op) {
	case SKOP_RMS_NORM:
		if (!is_floatish(p->steps[s.operands[0]].dtype)) NOC("rms_norm of an integer");
		return true;
	case SKOP_PHILOX:   /* computed by the plugin (philox_as_floats) */
		if (!philox_as_floats(p, i)) NOC("philox: its bits read other than as random_uniform() reads them (ggml has no 32-bit unsigned integers)");
		for (int a = 0; a < s.ndim; a++) if (s.dims[a] < 0) NOC("philox: unknown dimensions");
		return true;
	case SKOP_CAUSAL_CONV1D:   /* ggml_ssm_conv: the taps summed in Float32 (the decomposition rounds after each in the dtype of x) */
		if (s.noperands == 4) {   /* (compiler 4, item 1+4) a flat token batch: the plugin's slot kernel (conv_slots_own), tokens in turn */
			if (!varlen_pooled(p, i, 1, why, n)) return false;
			if (!host_readable(p, s.operands[3])) NOC("causal_conv1d over a flat token batch: the starts read on the host");
			const int64_t K = dim(s.operands[2], 1), C = dim(s.operands[0], 2);
			if (K != 3 && K != 4 && K != 5 && K != 6 && K != 7 && K != 8 && K != 9 && K != 15) NOC("causal_conv1d over a flat token batch of %lld taps", (long long)K);
			if (C % 128 || dim(s.operands[0], 0) != 1) NOC("causal_conv1d over a flat token batch: %lld channels (in 128s), one row", (long long)C);
			if (p->steps[s.operands[0]].dtype != SK_FLOAT16 && p->steps[s.operands[0]].dtype != SK_FLOAT32) NOC("causal_conv1d over a flat token batch in dtype %d", p->steps[s.operands[0]].dtype);
			if (p->steps[s.operands[1]].dtype != p->steps[s.operands[0]].dtype) NOC("causal_conv1d over a flat token batch: the state in another dtype than x");
		}
		for (int j = 0; j < 3; j++) for (int a = 0; a < p->steps[s.operands[j]].ndim; a++) if (dim(s.operands[j], a) < 0) NOC("causal_conv1d: unknown dimensions");
		if (!is_floatish(p->steps[s.operands[0]].dtype)) NOC("causal_conv1d of an integer");
		return true;
	case SKOP_SSM_SCAN: {   /* ggml_ssm_scan (Mamba2): x [B, T, H, P], dt [B, T, H], A [H], B and C [B, T, G, N], the state [B, H, P, N]; ggml-cuda runs d_state 128 or 256 and head dimensions in 16s */
		if (s.noperands == 7) NOC("ssm_scan over a flat token batch: the decomposition");   /* (compiler 4, item 1+4: ggml_ssm_scan takes one sequence a row) */
		for (int j = 0; j < 6; j++) for (int a = 0; a < p->steps[s.operands[j]].ndim; a++) if (dim(s.operands[j], a) < 0) NOC("ssm_scan: unknown dimensions");
		if (!is_floatish(p->steps[s.operands[0]].dtype)) NOC("ssm_scan of an integer");
		const int64_t N = dim(s.operands[5], 3), P = dim(s.operands[0], 3);
		if ((N != 128 && N != 256) || P % 16) NOC("ssm_scan with d_state %lld and head dimension %lld: ggml's kernel takes d_state 128 or 256 and head dimensions in 16s", (long long)N, (long long)P);
		return true;
	}
	case SKOP_CAST: {   /* (placement's report: the casts absorbed into their readers) */
		const sk_step &x = p->steps[s.operands[0]];
		if (s.dtype == SK_FLOAT32 && x.dtype == SK_FLOAT16) { if (why && n) snprintf(why, n, "a Float16 value its readers widen on load"); return true; }
		if (x.dtype == SK_Q8_1) { if (why && n) snprintf(why, n, "the dequantisation of a Q8_1 value: what its product reads"); return true; }
		if (s.dtype == SK_Q8_1) { if (why && n) snprintf(why, n, "held as Q8_0 by ggml's quantiser: ggml's integer products requantise it exactly, the others dequantise it on load"); return true; }
		NOC("a cast of its own");
	}
	case SKOP_ROPE: {   /* ggml's ROPE (NEOX for halves, NORM for pairs; freq_factors; attn_factor as its mscale): x [B, H, T, D], positions [T] or [B, 1, T] */
		const sk_step &x = p->steps[s.operands[0]], &ps = p->steps[s.operands[1]];
		if (x.ndim != 4) NOC("rope: x [B, H, T, D]");
		for (int a = 0; a < 4; a++) if (x.dims[a] < 0) NOC("rope: unknown dimensions");
		if (!(ps.ndim == 1 && ps.dims[0] == x.dims[2]) && !(ps.ndim == 3 && ps.dims[0] == x.dims[0] && ps.dims[1] == 1 && ps.dims[2] == x.dims[2]))
			NOC("rope: positions [T] (the same for every sequence) or [B, 1, T]");
		if (!is_floatish(s.dtype)) NOC("rope of an integer");
		if (x.dims[3] % 2) NOC("rope: an odd feature dimension (ggml's kernels take pairs of features: ggml-cuda aborted, ggml-cpu differed, round 73)");
		return true;
	}
	case SKOP_CLAMP:   /* ggml's CLAMP (fminf(fmaxf(x, min), max): a NaN gives min, where the operation says NaN stays: its numerics note) */
		if (!is_floatish(s.dtype) || s.dtype == SK_FLOAT64) NOC("clamp of an integer or in Float64");
		return true;
	case SKOP_SILU: case SKOP_GELU: case SKOP_ROPE_TABLES:
		if (!is_floatish(s.dtype)) NOC("%s of an integer", s.op_name);
		if (s.op == SKOP_ROPE_TABLES && dim(s.operands[0], p->steps[s.operands[0]].ndim - 1) < 0) NOC("rope: unknown feature dimension");
		return true;
	case SKOP_SOFTMAX: {
		int64_t ax = attr_i(s, "axis", -1), nd = p->steps[s.operands[0]].ndim;
		if (ax != -1 && ax != nd - 1) NOC("softmax: ggml's is over the last axis");
		if (!is_floatish(s.dtype)) NOC("softmax of an integer");
		return true;
	}
	case SKOP_ATTENTION: {
		if (s.noperands > 4) NOC("attention with sinks: its decomposition (attention_kv takes them)");
		if (s.noperands > 3) {   /* (round 86) a boolean mask, made additive (0 or -inf) and Float16 in the graph: numpy's broadcasting to [B, H, Tq, S] */
			const sk_step &m = p->steps[s.operands[3]];
			if (m.ndim < 0 || m.ndim > 4) NOC("attention: a mask of %d dimensions", m.ndim);
			for (int a = 0; a < m.ndim; a++) if (m.dims[a] < 0) NOC("attention: a mask of unknown dimensions");
			for (int a = 0; a < m.ndim; a++) {
				int64_t want = dim(s.operands[a >= m.ndim - 1 ? 1 : 0], a + 4 - m.ndim);
				if (a == m.ndim - 1) want = dim(s.operands[1], 2);   /* (its last axis: the keys) */
				if (m.dims[a] != 1 && m.dims[a] != want) NOC("attention: a mask whose axis %d (%lld) does not broadcast to %lld", a, (long long)m.dims[a], (long long)want);
			}
		}
		for (int j = 0; j < 3; j++) for (int a = 0; a < 4; a++) if (dim(s.operands[j], a) < 0) NOC("attention: unknown dimensions");
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* (compiler 4) a head dimension ggml's flash attention lacks (32, 48) but the plugin's own kernel has, on ggml-cuda, where the translation
		 * takes that kernel (SKOP_ATTENTION's vis_path: no mask, no soft cap, 64 queries or more, causal with keys at least the queries). Refused, a
		 * training step at heads of 32 ran the forward as its decomposition, its q, k and v copied and widened: 5 copies a layer, 30 % slower */
		/* (the device the program is for; one that names none: any ggml-cuda. Placed elsewhere, the translation's scores, softmax and product
		 * compute it, as for any head size ggml's flash attention lacks) */
		const int ad = p->device ? dev_by_name(p->device) : -1;
		bool any_cuda = false;
		for (const Dev &dv : devs) any_cuda = any_cuda || dv.cuda;
		const bool own_attn = (ad >= 0 ? devs[ad].cuda : any_cuda) && own_kernels && s.noperands == 3 && attr_f(s, "softcap", 0.0) == 0 && dim(s.operands[0], 2) >= 64
			&& dim(s.operands[2], 3) == dim(s.operands[0], 3) && skein_vision_attention_has(dim(s.operands[2], 3)) && (!attr_i(s, "causal", 0) || dim(s.operands[1], 2) >= dim(s.operands[0], 2));
#else
		const bool own_attn = false;
#endif
		if (!own_attn && !fa_head(dim(s.operands[1], 3))) NOC("attention: a head dimension of %lld (ggml-cuda's flash attention has 40, 64, 72, 80, 96, 112, 128, 192, 256, 320, 512, 576; the plugin's own kernel 32 to 160 from 64 queries on)", (long long)dim(s.operands[1], 3));
		if (attr_f(s, "softcap", 0.0) != 0 && dim(s.operands[1], 3) != 128 && dim(s.operands[1], 3) != 256 && dim(s.operands[1], 3) != 512) NOC("attention with a softcap and a head dimension of %lld (ggml-cuda's flash attention has the cap for 128, 256 and 512): the decomposition", (long long)dim(s.operands[1], 3));
		return true;
	}
	case SKOP_ATTENTION_GRAD:   /* (widen round 5) q, k, v, dy: the scores again, ggml's softmax and SOFT_MAX_BACK, four products (named()) */
		if (s.noperands > 4) NOC("attention_grad with a mask operand: its decomposition");
		if (attr_f(s, "softcap", 0.0) != 0.0) NOC("attention_grad with a softcap (Gemma 2): its decomposition");
		for (int j = 0; j < 4; j++) for (int a = 0; a < 4; a++) if (dim(s.operands[j], a) < 0) NOC("attention_grad: unknown dimensions");
		if (attr_i(s, "causal", 0) && dim(s.operands[1], 2) < dim(s.operands[0], 2)) NOC("attention_grad: causal with fewer keys than queries (rows that see no key)");
		if (dim(s.operands[0], 1) % dim(s.operands[1], 1)) NOC("attention_grad: query heads not a multiple of the key heads");
		return true;
	case SKOP_SOFTPLUS:   /* its decomposition, max(x, 0) + log(1 + exp(-|x|)), as ggml operations in Float32 */
		if (!is_floatish(s.dtype)) NOC("softplus of an integer");
		return true;
	case SKOP_CONV2D: {   /* ggml-cuda: the plugin's own (vision.cu) where the weight and the matmul precision allow; else ggml's im2col and a product */
		for (uint32_t j = 0; j < s.noperands; j++) for (int a = 0; a < p->steps[s.operands[j]].ndim; a++) if (dim(s.operands[j], a) < 0) NOC("conv2d: unknown dimensions");
		for (uint32_t j = 0; j < s.noperands; j++) if (!is_floatish(p->steps[s.operands[j]].dtype)) NOC("conv2d of an integer");
		if (s.dtype == SK_FLOAT64) NOC("conv2d in Float64");
		if (attr_i(s, "groups", 1) != 1) NOC("conv2d in %lld groups: its decomposition (a product per group)", (long long)attr_i(s, "groups", 1));
		const int64_t K = dim(s.operands[0], 1) * dim(s.operands[1], 2) * dim(s.operands[1], 3);
		if (K <= 0 || K > INT32_MAX || s.dims[2] * s.dims[3] > INT32_MAX || dim(s.operands[0], 2) * dim(s.operands[0], 3) > INT32_MAX || s.dims[0] <= 0 || s.dims[1] <= 0 || s.dims[2] * s.dims[3] <= 0)
			NOC("conv2d: an empty tensor, or sizes above 2^31");
		for (const char *an : { "stride_h", "stride_w", "pad_h", "pad_w", "dilation_h", "dilation_w" }) if (attr_i(s, an, 1) > INT32_MAX / 4) NOC("conv2d: %s above 2^29", an);
		return true;
	}
	case SKOP_BATCH_NORM: case SKOP_BATCH_NORM_GRAD: {   /* (widen round 11) ggml-cuda: the plugin's own (vision.cu); elsewhere ggml's sums and broadcasts */
		const sk_step &x = p->steps[s.operands[s.op == SKOP_BATCH_NORM ? 0 : 1]];
		if (x.ndim < 2 || x.ndim > 4) NOC("%s of %d dimensions (ggml has 4)", s.op_name, x.ndim);
		for (uint32_t j = 0; j < s.noperands; j++) for (int a = 0; a < p->steps[s.operands[j]].ndim; a++) if (dim(s.operands[j], a) <= 0) NOC("%s: unknown dimensions, or an empty tensor", s.op_name);
		for (uint32_t j = 0; j < s.noperands; j++) if (!is_floatish(p->steps[s.operands[j]].dtype) || p->steps[s.operands[j]].dtype == SK_FLOAT64) NOC("%s of an integer or in Float64", s.op_name);
		if (x.dims[0] * x.dims[1] * (x.ndim > 2 ? x.dims[2] : 1) * (x.ndim > 3 ? x.dims[3] : 1) > INT32_MAX) NOC("%s: sizes above 2^31", s.op_name);
		return true;
	}
	case SKOP_CONV2D_GRAD: {   /* (widen round 11) ggml-cuda: the plugin's own (vision.cu); elsewhere ggml's im2col, products and IM2COL_BACK where the device has it */
		/* (a claim holds for every device: dx as ggml's CONV_TRANSPOSE_2D, which every device has, takes one stride and no dilation; else
		 * IM2COL_BACK, which only ggml-cpu has, or vision.cu's kernels) */
		if (attr_i(s, "stride_h", 1) != attr_i(s, "stride_w", 1) || attr_i(s, "dilation_h", 1) != 1 || attr_i(s, "dilation_w", 1) != 1)
			for (const Dev &d : devs) {
				bool can = d.cpu;
#ifdef SKEIN_GGML_CUDA_KERNELS
				can = can || d.cuda;
#endif
				if (!can) NOC("conv2d_grad with two strides or a dilation: %s has no kernels for it (its decomposition)", d.name.c_str());
			}
		for (uint32_t j = 0; j < s.noperands; j++) for (int a = 0; a < 4; a++) if (dim(s.operands[j], a) <= 0) NOC("conv2d_grad: unknown dimensions, or an empty tensor");
		for (uint32_t j = 0; j < s.noperands; j++) if (!is_floatish(p->steps[s.operands[j]].dtype) || p->steps[s.operands[j]].dtype == SK_FLOAT64) NOC("conv2d_grad of an integer or in Float64");
		if (attr_i(s, "groups", 1) != 1) NOC("conv2d_grad in %lld groups: its decomposition", (long long)attr_i(s, "groups", 1));
		const int64_t K = dim(s.operands[1], 1) * dim(s.operands[2], 2) * dim(s.operands[2], 3), M = dim(s.operands[0], 2) * dim(s.operands[0], 3);
		if (K > INT32_MAX || M > INT32_MAX || dim(s.operands[1], 2) * dim(s.operands[1], 3) > INT32_MAX) NOC("conv2d_grad: sizes above 2^31");
		for (const char *an : { "stride_h", "stride_w", "pad_h", "pad_w", "dilation_h", "dilation_w" }) if (attr_i(s, an, 1) > INT32_MAX / 4) NOC("conv2d_grad: %s above 2^29", an);
		return true;
	}
	case SKOP_LAYER_NORM: {   /* ggml-cuda: the plugin's own (vision.cu); elsewhere its decomposition in ggml's operations */
		const sk_step &x = p->steps[s.operands[0]];
		if (x.ndim < 1 || x.ndim > 4) NOC("layer_norm of %d dimensions (ggml has 4)", x.ndim);
		for (int a = 0; a < x.ndim; a++) if (x.dims[a] <= 0) NOC("layer_norm: unknown dimensions, or an empty tensor");
		if (!is_floatish(x.dtype) || x.dtype == SK_FLOAT64) NOC("layer_norm of an integer or in Float64");
		for (uint32_t j = 1; j < s.noperands; j++) { const sk_step &w = p->steps[s.operands[j]]; if (w.ndim != 1 || w.dims[0] != x.dims[x.ndim - 1] || !is_floatish(w.dtype)) NOC("layer_norm: a weight or bias that is not [D]"); }
		if (x.dims[x.ndim - 1] > INT32_MAX) NOC("layer_norm: a last dimension above 2^31");
		return true;
	}
	case SKOP_LAYER_NORM_GRAD: {   /* (widen round 13) dy, x, weight, bias: ggml-cuda the plugin's own (vision.cu); elsewhere ggml's sums and broadcasts */
		const sk_step &x = p->steps[s.operands[1]];
		if (x.ndim < 1 || x.ndim > 4) NOC("layer_norm_grad of %d dimensions (ggml has 4)", x.ndim);
		for (uint32_t j = 0; j < 2; j++) for (int a = 0; a < x.ndim; a++) if (dim(s.operands[j], a) <= 0 || dim(s.operands[j], a) != x.dims[a]) NOC("layer_norm_grad: unknown dimensions, an empty tensor, or dy not x's shape");
		for (uint32_t j = 0; j < 4; j++) if (!is_floatish(p->steps[s.operands[j]].dtype) || p->steps[s.operands[j]].dtype == SK_FLOAT64) NOC("layer_norm_grad of an integer or in Float64");
		for (uint32_t j = 2; j < 4; j++) { const sk_step &w = p->steps[s.operands[j]]; if (w.ndim != 1 || w.dims[0] != x.dims[x.ndim - 1]) NOC("layer_norm_grad: a weight or bias that is not [D]"); }
		int64_t n = 1;
		for (int a = 0; a < x.ndim; a++) n *= x.dims[a];
		if (n + 2 * x.dims[x.ndim - 1] > INT32_MAX) NOC("layer_norm_grad: sizes above 2^31");
		return true;
	}
	case SKOP_GELU_GRAD:   /* (widen round 13) dy, x: ggml-cuda the plugin's own (vision.cu); elsewhere ggml's operations */
		if (!is_floatish(s.dtype) || s.dtype == SK_FLOAT64 || !is_floatish(p->steps[s.operands[0]].dtype)) NOC("gelu_grad of an integer or in Float64");
		for (int a = 0; a < s.ndim; a++) if (s.dims[a] < 0 || dim(s.operands[0], a) != s.dims[a]) NOC("gelu_grad: unknown dimensions, or dy not x's shape");
		return true;
	case SKOP_GROUP_NORM: {
		const sk_step &x = p->steps[s.operands[0]];
		if (x.ndim < 2 || x.ndim > 4) NOC("group_norm of %d dimensions (ggml has 4)", x.ndim);
		for (int a = 0; a < x.ndim; a++) if (x.dims[a] <= 0) NOC("group_norm: unknown dimensions, or an empty tensor");
		if (!is_floatish(x.dtype) || x.dtype == SK_FLOAT64) NOC("group_norm of an integer or in Float64");
		return true;
	}
	case SKOP_ATTENTION_KV: {
		if (attr_i(s, "varlen", 0)) {   /* (compiler 4, item 1+4) the flat token batch: its positions, slots and starts read on the host (the rows and blocks of each run) */
			for (int j = 5; j < 8; j++) if (!host_readable(p, s.operands[j])) NOC("attention_kv varlen: the positions, the slots and the starts must be inputs of the program (they are read on the host)");
			if (attr_i(s, "sinks", 0)) NOC("attention_kv varlen with sinks: the decomposition");
			if (p->steps[s.operands[3]].kind != SK_STEP_INPUT || p->steps[s.operands[4]].kind != SK_STEP_INPUT) NOC("attention_kv varlen: the caches must be inputs of the program (they are updated in place)");
			for (int j = 0; j < 8; j++) for (int a = 0; a < p->steps[s.operands[j]].ndim; a++) if (dim(s.operands[j], a) < 0) NOC("attention_kv varlen: unknown dimensions");
			if (p->steps[s.operands[0]].dtype != SK_FLOAT16 && p->steps[s.operands[0]].dtype != SK_FLOAT32) NOC("attention_kv varlen in dtype %d", p->steps[s.operands[0]].dtype);
			const int64_t d = dim(s.operands[3], 3), mx = attr_i(s, "cache_layout", 0) == 1 ? dim(s.operands[3], 1) : dim(s.operands[3], 2);
			if (!fa_head(d) || d >= 512) NOC("attention_kv varlen: a head dimension of %lld", (long long)d);
			if (mx < 16) NOC("attention_kv varlen over a cache of %lld positions (fewer than a block's 16)", (long long)mx);
			if (attr_f(s, "softcap", 0.0) != 0) NOC("attention_kv varlen with a softcap: the decomposition");
			return true;
		}
		const sk_step &pos = p->steps[s.operands[5]], &kc = p->steps[s.operands[3]];
		const uint32_t nkv = s.noperands - (attr_i(s, "sinks", 0) ? 1 : 0);   /* (the sinks, a weight, the last operand) */
		if (attr_i(s, "sinks", 0) && (p->steps[s.operands[s.noperands - 1]].dtype != SK_FLOAT32 || p->steps[s.operands[s.noperands - 1]].ndim != 1)) NOC("attention_kv: the sinks must be Float32 [heads]");
		if (nkv > 6 && (!host_readable(p, s.operands[6]) || !host_readable(p, s.operands[5]))) NOC("attention_kv: the positions and the slots must be inputs of the program (they are read on the host)");
		if (nkv <= 6 && pos.kind != SK_STEP_INPUT) NOC("attention_kv: the position must be an input of the program (it is read on the host)");
		if (kc.kind != SK_STEP_INPUT || p->steps[s.operands[4]].kind != SK_STEP_INPUT) NOC("attention_kv: the caches must be inputs of the program (they are updated in place)");
		for (int j = 0; j < 5; j++) for (int a = 0; a < p->steps[s.operands[j]].ndim; a++) if (dim(s.operands[j], a) < 0) NOC("attention_kv: unknown dimensions");
		if (p->steps[s.operands[0]].dtype != SK_FLOAT16 && p->steps[s.operands[0]].dtype != SK_FLOAT32) NOC("attention_kv in dtype %d", p->steps[s.operands[0]].dtype);
		if (!fa_head(dim(s.operands[3], 3))) NOC("attention_kv: a head dimension of %lld (ggml-cuda's flash attention has 40, 64, 72, 80, 96, 112, 128, 192, 256, 320, 512, 576)", (long long)dim(s.operands[3], 3));
		if (dim(s.operands[3], 3) >= 512) {   /* ggml-cuda's flash attention takes a head dimension of 512 only over key lengths in multiples of 256 (llama.cpp pads its cache): the slot form's views are the whole cache */
			const int64_t mx = attr_i(s, "cache_layout", 0) == 1 ? dim(s.operands[3], 1) : dim(s.operands[3], 2);
			if (nkv <= 6 || mx % 256 != 0) NOC("attention_kv with a head dimension of %lld over a cache of %lld positions (not slots, or not a multiple of 256): the decomposition", (long long)dim(s.operands[3], 3), (long long)mx);
		}
		if (attr_f(s, "softcap", 0.0) != 0 && dim(s.operands[3], 3) != 128 && dim(s.operands[3], 3) != 256 && dim(s.operands[3], 3) != 512) NOC("attention_kv with a softcap and a head dimension of %lld (ggml-cuda's flash attention has the cap for 128, 256 and 512): the decomposition", (long long)dim(s.operands[3], 3));
		return true;
	}
	case SKOP_SET_ROWS: {   /* ggml_set_rows into the pool, in place: the pool an input of the program that only the operation's own operands read before it */
		const sk_step &ps = p->steps[s.operands[0]];
		if (ps.kind != SK_STEP_INPUT) NOC("set_rows: the pool must be an input of the program (it is written in place)");
		if (!is_floatish(ps.dtype) || ps.dtype == SK_FLOAT64) NOC("set_rows of %s", sk_dtype_name((sk_dtype)ps.dtype));
		for (int j = 0; j < 3; j++) for (int a = 0; a < p->steps[s.operands[j]].ndim; a++) if (dim(s.operands[j], a) < 0) NOC("set_rows: unknown dimensions");
		std::vector<char> anc(i + 1, 0);
		std::vector<uint32_t> stk{ i };
		while (!stk.empty()) { uint32_t k = stk.back(); stk.pop_back(); for (uint32_t j = 0; j < p->steps[k].noperands; j++) { uint32_t o = (uint32_t)p->steps[k].operands[j]; if (o < i && !anc[o]) { anc[o] = 1; stk.push_back(o); } } }
		for (uint32_t k = 0; k < p->nsteps; k++) {
			if (k == i || p->steps[k].kind != SK_STEP_OP) continue;
			for (uint32_t j = 0; j < p->steps[k].noperands; j++)
				if (p->steps[k].operands[j] == s.operands[0] && !(k < i && anc[k])) NOC("set_rows: the pool is read after it is written (in place)");
		}
		return true;
	}
	case SKOP_GATED_DELTA_RULE: {
		if (s.noperands == 7) {   /* (compiler 4, item 1+4) a flat token batch: the plugin's slot kernel (gdn_slots_own), each sequence's tokens in turn */
			if (!varlen_pooled(p, i, 5, why, n)) return false;
			if (!host_readable(p, s.operands[6])) NOC("gated_delta_rule over a flat token batch: the starts read on the host");
			const int64_t d = dim(s.operands[0], 3);
			if (d != 16 && d != 32 && d != 64 && d != 128) NOC("gated_delta_rule over a flat token batch: a head dimension of %lld", (long long)d);
			if (p->steps[s.operands[5]].dtype != SK_FLOAT32 && p->steps[s.operands[5]].dtype != SK_FLOAT16) NOC("gated_delta_rule over a flat token batch: a state in dtype %d", p->steps[s.operands[5]].dtype);
			if (dim(s.operands[0], 0) != 1) NOC("gated_delta_rule over a flat token batch of more than one row");
		}
		if (dim(s.operands[0], 3) != dim(s.operands[2], 3) || dim(s.operands[0], 3) < 1) NOC("gated_delta_rule: ggml's needs dk == dv");
		{ int64_t d = dim(s.operands[2], 3); if (d != 16 && d != 32 && d != 64 && d != 128) NOC("gated_delta_rule: a head dimension of %lld (ggml-vulkan's kernel has 16, 32, 64, 128)", (long long)d);
		  if (d % 32) for (const Dev &x : devs) if (x.metal) NOC("gated_delta_rule: a head dimension of %lld (ggml-metal's kernel needs a multiple of 32; claims hold for every device)", (long long)d); }
		/* (round 103) the rows and the tokens may be unknown: a plan is made per input shape (its ggml graph then has them). Asked with them
		 * unknown (a pipeline stage keeps the symbolic sizes), it was not claimed, and the decomposition needs the number of tokens: a
		 * Qwen3.8-27B stage on a second ggml device failed with "the number of tokens of gated_delta_rule() must be known" */
		for (int a = 2; a < 4; a++) if (dim(s.operands[0], a) < 0 || dim(s.operands[2], a) < 0) NOC("gated_delta_rule: unknown heads or head dimension");
		return true;
	}
	case SKOP_RMS_NORM_GRAD: case SKOP_SOFTMAX_GRAD: case SKOP_SILU_GRAD: {   /* ggml's RMS_NORM_BACK, SOFT_MAX_BACK, SILU_BACK: Float32 */
		/* (widen round 9) BFloat16 and Float16 operands too, under fused kernels: widened, the kernel in Float32, the results rounded once to their
		 * dtypes; the decomposition rounds every step (SmolLM2's BF16 step ran its SwiGLU's silu_grad as 9 passes of [4096, 1536]) */
		for (uint32_t j = 0; j < s.noperands; j++) {
			const int dt = p->steps[s.operands[j]].dtype;
			if (dt == SK_FLOAT32) continue;
			if (dt != SK_BFLOAT16 && dt != SK_FLOAT16) NOC("%s: Float32 only (ggml's backward kernels)", s.op_name);
			if (!p->fused_kernels) NOC("%s: %s operands with fused kernels only (the kernel sums in Float32, the decomposition rounds every step)", s.op_name, sk_dtype_name((sk_dtype)dt));
		}
		if (s.op == SKOP_SOFTMAX_GRAD) { int64_t ax = attr_i(s, "axis", -1), nd = p->steps[s.operands[1]].ndim; if (ax != -1 && ax != nd - 1) NOC("softmax_grad: the last axis only"); }
		return true;
	}
	case SKOP_ROPE_GRAD: {   /* ggml's ROPE_BACK: as rope's claim */
		const sk_step &x = p->steps[s.operands[1]], &ps = p->steps[s.operands[2]];
		if (x.ndim != 4) NOC("rope_grad: x [B, H, T, D]");
		for (int a = 0; a < 4; a++) if (x.dims[a] < 0) NOC("rope_grad: unknown dimensions");
		if (ps.ndim != 1 || ps.dims[0] != x.dims[2]) NOC("rope_grad: positions [T] (the same for every sequence)");
		if (x.dims[3] % 2) NOC("rope_grad: an odd feature dimension (ggml's kernels take pairs of features)");
		for (int j = 0; j < 2; j++) {   /* (widen round 9: BFloat16 and Float16 under fused kernels, as rms_norm_grad's) */
			const int dt = p->steps[s.operands[j]].dtype;
			if (dt == SK_FLOAT32) continue;
			if (dt != SK_BFLOAT16 && dt != SK_FLOAT16) NOC("rope_grad: Float32 only");
			if (!p->fused_kernels) NOC("rope_grad: %s operands with fused kernels only", sk_dtype_name((sk_dtype)dt));
		}
		return true;
	}
	case SKOP_CROSS_ENTROPY: case SKOP_CROSS_ENTROPY_GRAD: {   /* ggml's CROSS_ENTROPY_LOSS(_BACK) (CUDA, CPU; elsewhere the same with ggml's softmax) */
		/* (widen round 7) logits of any rank (the leading axes are the rows: a language model's [B, T, V]), the mean or the sum, ignore_index:
		 * before, [N, V], the mean and no ignore_index only, so a model's loss always ran as its decomposition over the full vocabulary */
		const sk_step &l = p->steps[s.operands[s.op == SKOP_CROSS_ENTROPY ? 0 : 1]];
		bool known = l.ndim >= 2 && l.ndim <= 4;
		for (int a = 0; known && a < l.ndim; a++) known = l.dims[a] >= 1;
		if ((l.dtype != SK_FLOAT32 && l.dtype != SK_BFLOAT16 && l.dtype != SK_FLOAT16) || !known) NOC("%s: Float32, BFloat16 or Float16 logits [..., V] of 2 to 4 axes of known sizes", s.op_name);
		if (l.dims[l.ndim - 1] >= (1 << 24)) NOC("%s: a vocabulary over 2^24 (the labels are made with Float32 indices)", s.op_name);
		if (attr_i(s, "reduction", 0) == 2) NOC("%s: ggml's kernel gives the mean, not every row's loss", s.op_name);
		const int64_t ig = attr_i(s, "ignore_index", SK_NO_IGNORE_INDEX);
		if (ig != SK_NO_IGNORE_INDEX && (ig <= -(1 << 24) || ig >= (1 << 24))) NOC("%s: an ignore_index beyond 2^24 (compared in Float32)", s.op_name);
		return true;
	}
	case SKOP_ADAMW:   /* ggml's OPT_STEP_ADAMW on copies of p, m, v */
		for (uint32_t j = 0; j < 4; j++) if (p->steps[s.operands[j]].dtype != SK_FLOAT32) NOC("adamw: Float32 parameters and moments");
		return true;
	case SKOP_MATMUL_NBITS:
		if (attr_i(s, "block_size", 32) % 32) NOC("matmul_nbits: blocks of a multiple of 32 (ggml's Q4_0 has blocks of 32)");
		for (uint32_t j = 1; j < s.noperands; j++) if (p->steps[s.operands[j]].kind != SK_STEP_PARAM) NOC("matmul_nbits: the weights must be captured tensors (they are repacked once)");
		return true;
	default:
		NOC("%s has no kernel in ggml here", s.op_name ? s.op_name : "the operation");
	}
#undef NOC
}

/* (issue #12) the scales (sdt: Float16 or Float32) and the zero points (nibbles, absent: null) of a 4-bit weight with blocks of blk weights (a multiple of 32), as of blocks
 * of 32, each repeated blk / 32 times: what ggml's Q4_0 and the plugin's own products read. The weight's 4-bit values are as they are */
struct Blocks32 { std::shared_ptr<std::vector<uint8_t>> s, z; };
Blocks32 blocks32(const uint8_t *sb, const uint8_t *zb, int64_t N, int64_t K, int64_t blk, int sdt)
{
	const int64_t m = blk / 32, g = K / blk, nb = K / 32, esz = sdt == SK_FLOAT32 ? 4 : 2;
	Blocks32 b;
	b.s = std::make_shared<std::vector<uint8_t>>((size_t)(N * nb * esz));
	if (zb) b.z = std::make_shared<std::vector<uint8_t>>((size_t)((N * nb + 1) / 2), 0);
	for (int64_t n = 0; n < N; n++) for (int64_t gg = 0; gg < g; gg++) for (int64_t r = 0; r < m; r++) {
		const int64_t src = n * g + gg, dst = n * nb + gg * m + r;
		memcpy(b.s->data() + dst * esz, sb + src * esz, esz);
		if (zb) (*b.z)[dst / 2] |= (uint8_t)(((zb[src / 2] >> (4 * (src & 1))) & 15) << (4 * (dst & 1)));
	}
	return b;
}

/* (compiler 4) whether an attention_grad step's q, k and v are its forward's: the same steps, or casts of them between floating dtypes (autocast
 * gives the gradient BFloat16 copies of the forward's Float32 operands; the BFloat16 kernels round both alike, to nearest even), Float32 and BFloat16 only */
[[maybe_unused]] static bool attn_same_qkv(const sk_program *p, const sk_step &grad, const sk_step &fw)
{
	auto bf_or_f32 = [](int dt) { return dt == SK_FLOAT32 || dt == SK_BFLOAT16; };   /* (Float16 rounds otherwise) */
	auto strip = [&](int32_t k) {
		while (k >= 0 && p->steps[k].kind == SK_STEP_OP && p->steps[k].op == SKOP_CAST && bf_or_f32(p->steps[k].dtype) && bf_or_f32(p->steps[p->steps[k].operands[0]].dtype))
			k = p->steps[k].operands[0];
		return k;
	};
	for (int j = 0; j < 3; j++) if (strip(grad.operands[j]) != strip(fw.operands[j])) return false;
	return true;
}

/* the GT of a captured tensor of the program that is one of ggml's own device tensors, whole (not a view into one), or nullptr */
GT *param_gt(const sk_program *p, int32_t slot)
{
	const sk_step &s = p->steps[slot];
	if (s.kind != SK_STEP_PARAM || !p->params) return nullptr;
	const DLManagedTensorVersioned *t = p->params[s.index];
	if (!t || t->dl_tensor.device.device_type == kDLCPU || !contiguous(t->dl_tensor)) return nullptr;
	GT *g = gt_of(t);
	if (!g || g->dt != s.dtype || t->dl_tensor.data != g->m.dl_tensor.data || t->dl_tensor.byte_offset != g->m.dl_tensor.byte_offset || numel(t->dl_tensor) != numel(g->m.dl_tensor)) return nullptr;
	return g;
}

/* the bytes of a captured tensor of the program (CONST_PARAMS): host memory, or (0.1.0-beta1) a tensor on one of ggml's devices fetched to the host
 * once (GT::host, valid until the tensor is written; param_host_keep() holds it for a fill that runs later) */
/* (ternary round 1) whether the step is a Float32 [n, n] constant that is the normalised Sylvester-Walsh-Hadamard matrix of order n (a power of
 * two, 64 to 4096): H[i][j] = (-1)^popcount(i & j) / sqrt(n), as Float32 rounds it. A product with it is the fast Walsh-Hadamard transform, which
 * ggml runs without reading the matrix (GGML_HINT_SRC0_IS_HADAMARD: ggml-cuda, ggml-cpu, ggml-vulkan): n log n additions in place of n^2 products
 * (the rotated activations of Prism ML's Hadamard-folded models, bonsai-2) */
[[maybe_unused]] bool hadamard_param(const sk_program *p, int32_t slot)
{
	const sk_step &s = p->steps[slot];
	if (s.kind != SK_STEP_PARAM || s.dtype != SK_FLOAT32 || s.ndim != 2 || s.dims[0] != s.dims[1]) return false;
	const int64_t n = s.dims[0];
	if (n < 64 || n > 4096 || (n & (n - 1))) return false;
	const float *h = (const float *)param_bytes(p, slot);
	if (!h) return false;
	static std::mutex mu;
	static std::unordered_map<const float *, bool> seen;   /* (a model's few matrices, checked once each) */
	std::lock_guard<std::mutex> lk(mu);
	if (auto it = seen.find(h); it != seen.end()) return it->second;
	const float v = 1.0f / sqrtf((float)n);
	bool ok = true;
	for (int64_t i = 0; i < n && ok; i++) for (int64_t j = 0; j < n; j++) if (h[i * n + j] != (__builtin_popcountll((unsigned long long)(i & j)) & 1 ? -v : v)) { ok = false; break; }
	return seen[h] = ok;
}

const uint8_t *param_bytes(const sk_program *p, int32_t slot)
{
	const sk_step &s = p->steps[slot];
	if (s.kind != SK_STEP_PARAM || !p->params) return nullptr;
	const DLManagedTensorVersioned *t = p->params[s.index];
	if (!t || !contiguous(t->dl_tensor)) return nullptr;
	if (t->dl_tensor.device.device_type == kDLCPU) return (const uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset;
	GT *g = param_gt(p, slot);
	if (!g || g->written) return nullptr;   /* (a tensor that runs write, as a decode loop's tokens and positions: read where it is, never baked) */
	if (!g->host) {
		std::lock_guard<std::recursive_mutex> lk(g_mu);   /* (support checks call this without the device's lock: a run on the device's worker holds g_mu) */
		gt_wait_w(g);
		if (g->layout != LAYOUT_PLAIN) { gt_wait(g); heads_transpose(g->t, g->dev); g->layout = LAYOUT_PLAIN; }   /* (its meaning, in its own order) */
		auto h = std::make_shared<std::vector<uint8_t>>((size_t)sk_dtype_bytes((sk_dtype)g->dt, numel(t->dl_tensor)) + 1);
		get_held(g->t, g->dt, h->data(), last_dim(t->dl_tensor), g->dev);
		g->host = h;
	}
	if (std::find(tl_bake_srcs.begin(), tl_bake_srcs.end(), g) == tl_bake_srcs.end()) tl_bake_srcs.push_back(g);
	return g->host->data();
}

std::shared_ptr<std::vector<uint8_t>> param_host_keep(const sk_program *p, int32_t slot)
{
	GT *g = param_gt(p, slot);
	return g ? g->host : nullptr;
}

/* (compiler round 1) a generated kernel of step s on device d (its operands and results held in these dtypes): compiled by libskein (Slang, its
 * cache on disk), loaded on the device, kept for the process. Null: why (a failure is kept too: asked again, the same answer) */
/* (compiler round 5) the row stride, in elements, of a generated kernel's operand t that holds `inner` elements a row: the distance between
 * the starts of two rows. t's first axes hold a row's elements, contiguous, and one axis after them the rows (a slice of the rows of a wider
 * value: the q, k and v of one joined product; a contiguous value: `inner`). -1 where t is not such a value (permuted, a step inside a row) */
static int64_t gen_row_stride(const ggml_tensor *t, int64_t inner)
{
	const size_t es = ggml_type_size(t->type);
	if (ggml_blck_size(t->type) != 1 || inner <= 0) return -1;
	int d = 0;
	int64_t n = 1;
	while (d < GGML_MAX_DIMS && n < inner) n *= t->ne[d++];
	if (n != inner) return -1;
	for (int i = 0; i < d; i++) if (t->nb[i] != (i ? t->nb[i - 1] * (size_t)t->ne[i - 1] : es)) return -1;
	int r = d;
	while (r < GGML_MAX_DIMS && t->ne[r] == 1) r++;
	if (r >= GGML_MAX_DIMS) return inner;   /* (one row) */
	for (int i = r + 1; i < GGML_MAX_DIMS; i++) if (t->ne[i] != 1) return -1;
	if (t->nb[r] < (size_t)inner * es || t->nb[r] % es || t->nb[r] / es > (size_t)INT32_MAX) return -1;
	return (int64_t)(t->nb[r] / es);
}

GenKernel *gen_kernel_get(const sk_step &s, int d, const std::vector<int32_t> &held, std::string &why)
{
	const sk_attr *src = attr(s, "source"), *entry = attr(s, "entry"), *oe = attr(s, "row_elems");
	if (!src || src->kind != SK_ATTR_STRING || !entry || entry->kind != SK_ATTR_STRING || !oe || oe->kind != SK_ATTR_INTS) { why = "a generated kernel without its source"; return nullptr; }
	const std::string &nm = devs[d].name;
	const bool vk = devs[d].vulkan;
	int cdev = -1, shmax = 0;
	uint32_t max_groups = 0;
	char arch[48] = "";
	if (vk) {   /* (vulkan round 1) the device's limits, and the numerics it must hold to (denormals, infinity and NaN preserved: what CUDA does) */
#ifdef SKEIN_GGML_VULKAN_KERNELS
		SkGenVkInfo vi;
		char e[300] = "";
		if (!backend_of(d)) { why = devs[d].name + " did not start (" + devs[d].start_error + ")"; return nullptr; }
		if (skein_genvk_device(backend_of(d), &vi, e, sizeof e)) { why = e; return nullptr; }
		if (!vi.bda) { why = nm + " has no buffer device addresses"; return nullptr; }
		if (!vi.infnan32) { why = nm + " does not preserve infinity and NaN in Float32 (shaderSignedZeroInfNanPreserveFloat32)"; return nullptr; }
		/* denormals: kept where the device promises it (shaderDenormPreserveFloat32); the RTX 3090's driver does not, and flushes them in every Float32
		 * operation (measured: a denormal times 2 and the smallest normal times 0.5 are 0), ggml-vulkan's own kernels as much as these */
		shmax = (int)vi.shared_max;
		max_groups = vi.max_groups_x;
		/* (compiler round 3) the device's cooperative matrices, for the products of a kernel that can use them, where the group's memory has room for the operands' copies too */
		const bool coop = vi.coopmat && attr_i(s, "shared_units", 0) > 0 && attr_i(s, "shared", 0) + attr_i(s, "shared_units", 0) <= (int64_t)vi.shared_max && !getenv("SKEIN_KERNEL_NO_UNITS");
		snprintf(arch, sizeof arch, "%sinfnan%s", vi.denorm32 ? "denorm," : "", coop ? ",coopmat" : "");
		const int64_t th = attr_i(s, "threads", 0);
		if (th > (int64_t)vi.max_invocations || th > (int64_t)vi.max_group_x) { why = "it runs " + std::to_string(th) + " threads a group, " + nm + " allows " + std::to_string(std::min(vi.max_invocations, vi.max_group_x)); return nullptr; }
		if (8 * (int64_t)held.size() > (int64_t)vi.max_push) { why = "it has " + std::to_string(held.size()) + " operands and results, " + nm + " takes " + std::to_string(vi.max_push / 8) + " (push constants)"; return nullptr; }
#else
		why = "the plugin was built without its Vulkan kernels";
		return nullptr;
#endif
	} else {
#ifdef SKEIN_GGML_CUDA_KERNELS
		cdev = nm.rfind("ggml-cuda:", 0) == 0 ? atoi(nm.c_str() + 10) : -1;
		if (cdev < 0 || skein_gen_device(cdev, &shmax, arch, sizeof arch)) { why = "the CUDA device of " + nm + " is not found"; return nullptr; }
#else
		why = "the plugin was built without its CUDA kernels";
		return nullptr;
#endif
	}
	std::string key = (vk ? nm : std::to_string(cdev)) + "|" + arch + "|";
	for (int32_t h : held) key += std::to_string(h) + ",";
	key += "|";
	key += src->u.s;
	static std::map<std::string, std::string> failed;
	std::lock_guard<std::mutex> lk(g_gen_mu);
	auto it = g_gen.find(key);
	if (it != g_gen.end()) return it->second.get();
	auto ft = failed.find(key);
	if (ft != failed.end()) { why = ft->second; return nullptr; }
	if (attr_i(s, "shared", 0) > shmax) { why = "it needs " + std::to_string(attr_i(s, "shared", 0)) + " bytes of shared memory a group, " + nm + " has " + std::to_string(shmax); failed[key] = why; return nullptr; }
	std::string dkey = nm + "|" + devs[d].phys;
	sk_kernel_target t;
	memset(&t, 0, sizeof t);
	t.struct_size = sizeof t; t.target = vk ? "spirv" : "cuda"; t.arch = arch; t.device_key = dkey.c_str(); t.held = held.data(); t.nheld = held.size();
	sk_kernel_code c;
	if (sk_kernel_compile(src->u.s, entry->u.s, &t, &c) != SK_OK) { why = sk_last_error()->message ? sk_last_error()->message : "it does not compile"; failed[key] = why; return nullptr; }
	std::unique_ptr<GenKernel> k(new GenKernel());
	k->ptx.assign((const char *)c.code, c.size);
	k->compile_ms = c.compile_ms; k->cached = c.cached;
	sk_kernel_code_free(&c);
	k->entry = entry->u.s;
	k->vulkan = vk;
	k->nptrs = (int)held.size();
	k->max_groups = max_groups;
	k->threads = (int)attr_i(s, "threads", 0);
	k->splits = (int)attr_i(s, "splits", 1);
	k->sub_rows = std::max<int64_t>(1, attr_i(s, "sub_rows", 1));
	k->rows_a_group = (int)std::max<int64_t>(1, attr_i(s, "rows_a_group", 1));   /* (compiler 4) a warp a row: rows / rows_a_group groups */
	k->shared = attr_i(s, "shared", 0);
	k->row_elems.assign(oe->u.ints.data, oe->u.ints.data + oe->u.ints.count);
	for (int64_t e : k->row_elems) k->row_total += e;
	if (const sk_attr *rs = attr(s, "in_rowstride"); !vk && rs && rs->kind == SK_ATTR_INTS) for (size_t j = 0; j < rs->u.ints.count; j++) k->row_stride.push_back(rs->u.ints.data[j]);
	k->cuda_dev = cdev;
	[[maybe_unused]] char err[600] = "";
	if (k->threads <= 0 || k->row_total <= 0) { why = "a generated kernel's launch shape is out of range"; failed[key] = why; return nullptr; }
	if (vk) {
#ifdef SKEIN_GGML_VULKAN_KERNELS
		if (!backend_of(d)) { why = devs[d].name + " did not start (" + devs[d].start_error + ")"; return nullptr; }
		if (skein_genvk_load(backend_of(d), k->ptx.data(), k->ptx.size(), k->nptrs, &k->fn, err, sizeof err)) { why = err; failed[key] = why; return nullptr; }
#endif
	} else {
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (skein_gen_load(cdev, k->ptx.c_str(), k->entry.c_str(), &k->fn, err, sizeof err)) { why = err; failed[key] = why; return nullptr; }
#endif
	}
	GenKernel *r = k.get();
	g_gen_set.insert(r);
	g_gen[key] = std::move(k);
	return r;
}

int64_t gen_rows(const sk_step &s, const std::vector<int64_t> &res_n, const std::vector<int64_t> &op_n, std::string &why)
{
	const sk_attr *re = attr(s, "row_elems"), *im = attr(s, "in_mult"), *is = attr(s, "in_static");
	if (!re || re->kind != SK_ATTR_INTS || !re->u.ints.count || !im || !is || im->u.ints.count != is->u.ints.count) { why = "a generated kernel without its sizes"; return -1; }
	int64_t n = attr_i(s, "rows", 0);
	if (n < 0) {   /* the rows known only when it runs: from the first result */
		if (res_n.empty() || res_n[0] < 0) return 0;
		if (re->u.ints.data[0] <= 0 || res_n[0] % re->u.ints.data[0]) { why = "a generated kernel's result of other sizes"; return -1; }
		n = res_n[0] / re->u.ints.data[0];
	}
	for (size_t q = 0; q < res_n.size() && q < re->u.ints.count; q++)
		if (res_n[q] >= 0 && res_n[q] != n * re->u.ints.data[q]) { why = "a generated kernel's result " + std::to_string(q) + " of " + std::to_string(res_n[q]) + " elements, not " + std::to_string(n) + " rows of " + std::to_string(re->u.ints.data[q]); return -1; }
	for (size_t j = 0; j < op_n.size() && j < im->u.ints.count; j++) {
		int64_t m = im->u.ints.data[j], st = is->u.ints.data[j];
		if (m < 0 || op_n[j] < 0) continue;
		int64_t want = m ? n * m * st : st;
		if (op_n[j] != want) { why = "a generated kernel's operand " + std::to_string(j) + " of " + std::to_string(op_n[j]) + " elements, not " + std::to_string(want) + " (made for other sizes)"; return -1; }
	}
	if (n * (int64_t)std::max<int64_t>(1, re->u.ints.data[0]) >= ((int64_t)1 << 31) || n > INT32_MAX) { why = "a generated kernel of 2^31 elements or more"; return -1; }
	return n;
}

/* (compiler round 1) a generated kernel as an own node (compute_own_ops launches it); one result: the node's value; several: gen_holder_own */
bool Tr::gen_kernel(uint32_t i, const sk_step &s)
{
	if (!(cuda && own_kernels) && !(vulkan && vk_kernels)) return no("a generated kernel off ggml-cuda and ggml-vulkan");
	if (vulkan && !vulkan_kernels_wanted()) return no("generated kernels on Vulkan are off; SKEIN_VULKAN_KERNELS=1 turns them on");
	if (s.noperands >= GGML_MAX_SRC) return no("a generated kernel of %u operands (an own node takes %d)", s.noperands, GGML_MAX_SRC - 1);
	const sk_attr *od = attr(s, "out_dtypes");
	if (!od || od->kind != SK_ATTR_INTS) return no("a generated kernel without its results' dtypes");
	std::vector<ggml_tensor *> args;
	std::vector<int32_t> hv;
	for (uint32_t j = 0; j < s.noperands; j++) {
		ggml_tensor *t = v[s.operands[j]].t;
		if (!t) return no("a generated kernel's operand %u is not a value here", j);
		/* (compiler round 5) a view whose rows lie apart is read as it is where the kernel takes the operand's row stride (CUDA): the
		 * q and k norms of a decode step of several rows each read a slice of the joined q/k/v product, 56 copies a step of Qwen3-0.6B */
		const sk_attr *rsa = attr(s, "in_rowstride");
		const bool by_rows = cuda && rsa && rsa->kind == SK_ATTR_INTS && j < rsa->u.ints.count && rsa->u.ints.data[j] != 0 && gen_row_stride(t, rsa->u.ints.data[j]) > 0 && !getenv("SKEIN_KERNEL_NO_ROW_STRIDE");
		if (!ggml_is_contiguous(t) && !by_rows) t = ggml_cont(g, t);
		int h = t->type == GGML_TYPE_F32 ? SK_FLOAT32 : t->type == GGML_TYPE_F16 ? SK_FLOAT16 : t->type == GGML_TYPE_BF16 ? SK_BFLOAT16 : t->type == GGML_TYPE_I32 ? SK_INT32 : -1;
		if (h < 0) return no("a generated kernel's operand of ggml type %s", ggml_type_name(t->type));
		args.push_back(t);
		hv.push_back(h);
	}
	std::vector<int> odt;
	std::vector<ggml_type> rt;   /* (each result's ggml type) */
	for (size_t k = 0; k < od->u.ints.count; k++) {
		int dt = (int)od->u.ints.data[k], h = dt == SK_BOOL ? SK_FLOAT32 : held(dt);
		ggml_type gt = gtype(h);
		if (ggml_blck_size(gt) != 1) return no("a generated kernel with a result held in blocks");
		rt.push_back(gt);
		odt.push_back(dt == SK_BOOL ? SK_BOOL : h);
		hv.push_back(h);
	}
	if (rt.empty()) return no("a generated kernel without results");
	if (rt.size() > 1 && s.noperands + 1 >= GGML_MAX_SRC) return no("a generated kernel of %u operands and %zu results (an own node takes %d sources)", s.noperands, rt.size(), GGML_MAX_SRC - 1);
	std::string w;
	GenKernel *k = gen_kernel_get(s, pl->dev, hv, w);
	if (!k) return no("a generated kernel: %s", w.c_str());
	if (k->row_elems.size() != rt.size()) return no("a generated kernel whose results and their sizes do not agree");
	/* (compiler round 2) the rows: the run's (the results' sizes), checked against the operands' */
	std::vector<int64_t> rn(k->row_elems.size(), -1), on;
	for (ggml_tensor *t : args) on.push_back(ggml_nelements(t));
	for (uint32_t j = i + 1; j < p->nsteps; j++) {
		const sk_step &rs = p->steps[j];
		int64_t ne[4];
		if (rs.kind == SK_STEP_OP && rs.op == SKOP_RESULT && rs.operands[0] == (int32_t)i && (size_t)rs.iv[0] < rn.size() && ne_of(rs, ne)) rn[(size_t)rs.iv[0]] = ne[0] * ne[1] * ne[2] * ne[3];
	}
	int64_t rows = gen_rows(s, rn, on, w);
	if (rows == 0 && check) rows = 1;   /* (supports(): a program of sizes not known yet; the plan of a run knows them) */
	if (rows <= 0) return no("%s", rows ? w.c_str() : "a generated kernel whose rows are not known");
	const int64_t groups = (rows * k->sub_rows + k->rows_a_group - 1) / k->rows_a_group * k->splits;   /* (compiler 4: sub-rows, rows a group) */
	if (k->vulkan && (uint64_t)groups > k->max_groups) return no("a generated kernel of %lld groups, %s takes %u", (long long)groups, devs[pl->dev].name.c_str(), k->max_groups);
	/* one result: the kernel's node holds it. Several: the kernel's node holds the first, a node each for the others (gen_holder_own) */
	const size_t nr = k->row_elems.size();
	ggml_tensor *node = ggml_custom_4d(g, rt[0], rows * k->row_elems[0], 1, 1, 1, args.data(), (int)args.size(), own_op_cpu, 1, k);
	std::vector<ggml_tensor *> rnode{ node };
	if (nr > 1) {
		std::vector<ggml_tensor *> srcs = args;
		srcs.push_back(node);
		for (size_t q = 1; q < nr; q++) rnode.push_back(ggml_custom_4d(g, rt[q], rows * k->row_elems[q], 1, 1, 1, srcs.data(), (int)srcs.size(), own_op_cpu, 1, const_cast<int *>(&gen_holder_own)));
		pl->gen_results[node].assign(rnode.begin() + 1, rnode.end());
		pl->gen_result_nodes += (int)nr;
		/* (every result is made, read or not: the kernel writes it; the graph's order is settled by gen_results_adjacent()) */
		if (gf) for (ggml_tensor *t : rnode) ggml_build_forward_expand(gf, t);
	}
	pl->own_ops = true;
	pl->gen_kernels++;
	pl->gen_nodes.insert(node);
	if (k->splits > 1) pl->gen_split++;
	if (const sk_attr *lb = attr(s, "label"); lb && lb->kind == SK_ATTR_STRING && lb->u.s && strstr(lb->u.s, "fused from")) pl->gen_fused++;
	std::vector<Val> r;
	for (size_t q = 0; q < nr; q++) {
		ggml_tensor *vw = rnode[q];
		for (uint32_t j = i + 1; j < p->nsteps; j++) {
			const sk_step &rs = p->steps[j];
			int64_t ne[4];
			if (rs.kind == SK_STEP_OP && rs.op == SKOP_RESULT && rs.operands[0] == (int32_t)i && rs.iv[0] == (int64_t)q && ne_of(rs, ne)) { vw = ggml_reshape_4d(g, vw, ne[0], ne[1], ne[2], ne[3]); break; }
		}
		r.push_back({ vw, odt[q] });
	}
	res[i] = r;
	return true;
}

/* (tp round 3) a collective's payload, from its node: the operand (src[0], Float32, contiguous) and the result */
static TpShape tp_shape(const TpColl &c, const ggml_tensor *x)
{
	TpShape sh;
	sh.n = ggml_nelements(x);
	if (c.kind == 1) {
		for (int a = 0; a < c.gaxis; a++) sh.inner *= x->ne[a];
		for (int a = c.gaxis + 1; a < 4; a++) sh.outer *= x->ne[a];
		for (int q = 0; q < c.k; q++) { sh.off[q] = sh.total; sh.total += c.sizes[q]; }
	}
	return sh;
}
/* ggml-cpu runs a collective as a custom operation of one task: the protocol on the host (tp_coll.cpp); a failure is the group's error, which the run reads */
static void tp_coll_cpu(ggml_tensor *dst, int ith, int, void *ud)
{
	if (ith) return;
	const TpColl &c = *(const TpColl *)ud;
	tp_cpu_collective(c, tp_shape(c, dst->src[0]), (const float *)dst->src[0]->data, (float *)dst->data);
}

bool Tr::tp_collective(uint32_t i, const sk_step &s)
{
	const sk_step &xs = p->steps[s.operands[0]];
	if (xs.dtype != SK_FLOAT32) return no("a collective of dtype %d (Float32 only)", xs.dtype);
	if (!cuda && !cpu && pl->dev >= 0 && !check) return no("a tensor-parallel collective on %s, which is neither ggml-cuda nor ggml-cpu", devs[pl->dev].name.c_str());   /* (a check of what the backend runs may name another device than the run: the run's device decides) */
#ifndef SKEIN_GGML_CUDA_KERNELS
	if (cuda) return no("a tensor-parallel collective on ggml-cuda: the plugin was built without its CUDA kernels");
#endif
	TpColl c;
	c.id = attr_i(s, "group", 0); c.rank = (int)attr_i(s, "rank", 0); c.k = (int)attr_i(s, "size", 0); c.kind = (int)attr_i(s, "kind", 0);
	c.point = (int)attr_i(s, "point", 0); c.timeout_ms = attr_i(s, "timeout_ms", 60000);
	if (c.k < 1 || c.k > TP_MAX || c.rank < 0 || c.rank >= c.k) return no("a collective of %d devices (at most %d)", c.k, TP_MAX);
	ggml_tensor *x = cont(v[s.operands[0]].t);
	int64_t ne[4] = { x->ne[0], x->ne[1], x->ne[2], x->ne[3] };
	if (c.kind == 1) {
		const int nd = xs.ndim, ax = (int)attr_i(s, "axis", 0);
		if (nd < 1 || nd > 4 || ax < 0 || ax >= nd) return no("an all-gather along axis %d of %d", ax, nd);
		c.gaxis = nd - 1 - ax;
		const sk_attr *sz = attr(s, "sizes");
		if (!sz || sz->kind != SK_ATTR_INTS || (int)sz->u.ints.count != c.k) return no("an all-gather without its devices' sizes");
		int64_t tot = 0;
		for (int q = 0; q < c.k; q++) { c.sizes[q] = sz->u.ints.data[q]; tot += c.sizes[q]; }
		ne[c.gaxis] = tot;
	}
	pl->tp_colls.push_back(c);
	ggml_tensor *args[2] = { x, tp_last };
	const int nargs = tp_last ? 2 : 1;
	ggml_tensor *r;
	if (cuda) { r = ggml_custom_4d(g, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3], args, nargs, own_op_cpu, 1, &pl->tp_colls.back()); pl->own_ops = true; }
	else r = ggml_custom_4d(g, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3], args, nargs, tp_coll_cpu, 1, &pl->tp_colls.back());
	tp_last = r;
	res[i] = { Val{ r, SK_FLOAT32 } };
	return true;
}

bool Tr::named(uint32_t i, const sk_step &s)
{
	char cw[200];
	if (!claims_step(p, i, cw, sizeof cw)) return no("%s", cw);
	auto O = [&](uint32_t j) -> Val & { return v[s.operands[j]]; };
	auto st = [&](uint32_t j) -> const sk_step & { return p->steps[s.operands[j]]; };
	switch (s.op) {
	case SKOP_RMS_NORM: {
		const sk_step &x = st(0);
		int dt = x.dtype;
		ggml_tensor *wv = nullptr;
		if (s.noperands > 1) {
			wv = O(1).t;
			int hd = attr_i(s, "cast_before_scale", 0) ? dt : SK_FLOAT32;
			wv = f32(as_dt(wv, hd));
			if (attr_i(s, "offset", 0)) {   /* w + 1 in the dtype of the scaling, as the decomposition: once, for a Float32 weight in host memory */
				const uint8_t *wb = param_bytes(p, s.operands[1]);
				if (wb && st(1).dtype == SK_FLOAT32 && hd == SK_FLOAT32) {
					int64_t n = st(1).dims[st(1).ndim - 1], ne[4] = { n, 1, 1, 1 };
					HostFill b = [n, wb](uint8_t *d) { for (int64_t k = 0; k < n; k++) { float f; memcpy(&f, wb + 4 * k, 4); f = f + 1.0f; memcpy(d + 4 * k, &f, 4); } };   /* (made when uploaded, and again from the same bytes when their device tensor was written) */
					char key[48]; snprintf(key, sizeof key, "w+1:%p", (const void *)wb);
					wv = host_weight(GGML_TYPE_F32, ne, std::move(b), key);
				} else wv = f32(as_dt(ggml_scale_bias(g, wv, 1.0f, 1.0f), hd));
			}
		}
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (cuda && !check && add_norm(i, s, wv)) return true;
#endif
		ggml_tensor *h = ggml_rms_norm(g, f32(O(0).t), (float)attr_f(s, "eps", 1e-6));
		if (attr_i(s, "cast_before_scale", 0) && dt != SK_FLOAT32) h = f32(as_dt(h, dt));
		if (wv) h = ggml_mul(g, h, wv);
		v[i] = { as_dt(h, dt), dt };
		return true;
	}
	case SKOP_CAUSAL_CONV1D: {   /* x [B, T, C], state [B, C, K-1], w [C, K] -> y [B, T, C], the new state [B, C, K-1] */
		const sk_step &xs = st(0), &ss = st(1);
		int64_t T = xs.dims[1], C = xs.dims[2], B = xs.dims[0], K1 = ss.dims[2];
		ggml_tensor *x0 = cont(O(0).t), *s0 = cont(O(1).t), *win = nullptr, *win_own = nullptr, *wf = f32(cont(O(2).t));
#ifdef SKEIN_GGML_CUDA_KERNELS
		const bool varlen = s.noperands == 4;   /* (compiler 4, item 1+4) a flat token batch: only this lowering (the claim checked its form); the option conv_slots does not apply */
		if (cuda && (pl->conv_slots || varlen) && (T == 1 || varlen) && B >= 1 && C % 128 == 0 && !check && (x0->type == GGML_TYPE_F16 || x0->type == GGML_TYPE_F32)) {   /* (C, K: where ggml-cuda's ssm_conv runs, whose sum this is) */
			/* (round 92) one token of several rows of a slot pool: state = take(pool, slots) (or the where of slot_reset, which is the take), the new
			 * state written back only by set_rows(pool, slots, it), a result of the program. The window is read and moved on where it sits
			 * (conv_slots_own): no gather, concat, strided copy and write-back per layer (about 20 us of a 27B decode step's layer at 8 rows). (ternary
			 * round 3) One row too: ggml's path copied its new state back, a 122,880-byte copy node of 5.7 us a layer of bonsai-2 27B's step at B = 1 */
			int32_t k1 = s.operands[1], tk = k1, sr = -1;
			const sk_step &w1 = p->steps[k1];
			if (w1.kind == SK_STEP_OP && w1.op == SKOP_WHERE && uses[k1] == 1 && v[k1].t == v[w1.operands[2]].t) tk = w1.operands[2];
			const sk_step &t = p->steps[tk];
			int32_t pool = t.kind == SK_STEP_OP && t.op == SKOP_TAKE && t.iv[0] == 0 && uses[tk] == 1 ? t.operands[0] : -1;
			if (pool >= 0 && p->steps[pool].kind == SK_STEP_INPUT && p->steps[pool].ndim == 3 && uses[pool] == 2)
				for (uint32_t j = i + 1; j < p->nsteps && sr < 0; j++) {
					const sk_step &rs = p->steps[j];
					if (rs.kind != SK_STEP_OP || rs.op != SKOP_RESULT || rs.operands[0] != (int32_t)i || rs.iv[0] != 1 || uses[j] != 1) continue;
					for (uint32_t q = j + 1; q < p->nsteps && sr < 0; q++) {
						const sk_step &w = p->steps[q];
						if (w.kind != SK_STEP_OP || w.op != SKOP_SET_ROWS || w.operands[0] != pool || w.operands[1] != t.operands[1] || w.operands[2] != (int32_t)j || uses[q] != 1) continue;
						for (uint32_t o = 0; o < p->noutputs; o++) if (p->outputs[o] == (int32_t)q) sr = (int32_t)q;
					}
				}
			ggml_tensor *pool_t = sr >= 0 ? v[pool].t : nullptr, *ixs = sr >= 0 ? v[t.operands[1]].t : nullptr;
			int64_t K = K1 + 1;
			if (pool_t && ixs && pool_t->type == x0->type && ggml_is_contiguous(pool_t) && !pool_t->view_src && wf->ne[0] == K && (K == 3 || K == 4 || K == 5 || K == 6 || K == 7 || K == 8 || K == 9 || K == 15)) {   /* (the sum in the order of ggml's, whose kernel takes 3, 4, 5, 9, 15: a kernel of fewer taps is those with zero taps in front, the same sum) */
				ggml_tensor *ix = ixs->type == GGML_TYPE_I32 ? cont(ixs) : ggml_cast(g, ixs, GGML_TYPE_I32);
				/* (ternary round 10) x as it is where its rows are apart in memory (a joined product's rows: the kernel takes their stride), not
				 * copied first (a copy node of 3.4 us a layer of the 27B's 8-row step) */
				ggml_tensor *xr = O(0).t;
				if (!varlen && xr->type == x0->type && xr->ne[0] == C && xr->ne[1] == 1 && xr->nb[0] == ggml_type_size(xr->type) && (xr->ne[3] == 1 || xr->nb[3] == xr->ne[2] * xr->nb[2])) x0 = xr;
				ggml_tensor *args[5] = { x0, pool_t, ix, wf, varlen ? ggml_cast(g, O(3).t, GGML_TYPE_I32) : nullptr };
				ggml_tensor *o = ggml_custom_4d(g, GGML_TYPE_F32, C, T, B, 1, args, varlen ? 5 : 4, own_op_cpu, 1, &conv_slots_own[attr_i(s, "silu", 0) ? 1 : 0]);
				pl->own_ops = true;
				pl->slot_checks.push_back({ t.operands[1], p->steps[pool].dims[0] });
				gdn_in_place.insert(sr);
				res[i] = { { as_dt(o, xs.dtype), xs.dtype }, { o, SK_FLOAT32 } };   /* (the new state: read by the set_rows only, which is the pool) */
				return true;
			}
		}
		/* (compiler 4) check mode: the claim checked the form (as gated_delta_rule's) */
		if (varlen && check) { ggml_tensor *o = ggml_new_tensor_4d(g, GGML_TYPE_F32, C, T, B, 1); res[i] = { { as_dt(o, xs.dtype), xs.dtype }, { O(1).t, ss.dtype } }; return true; }   /* (the new state as the old: the set_rows checks its shape) */
#endif
		if (s.noperands == 4) return no("causal_conv1d over a flat token batch: not in the form the slot kernel takes");
		if (x0->type == s0->type && x0->type == GGML_TYPE_F16) {   /* the window in the dtype of x and the state: the new state is a part of it, exactly */
			ggml_tensor *xt16 = copy(ggml_transpose(g, ggml_reshape_3d(g, x0, C, T, B)));
			win_own = runs(ggml_concat(g, s0, xt16, 0));
			if (win_own) win = f32(win_own);
		}
		if (!win) {
			ggml_tensor *xt = copy(ggml_transpose(g, ggml_reshape_3d(g, f32(x0), C, T, B)));   /* [T, C, B] in ggml's order: ours [B, C, T] */
			win = ggml_concat(g, f32(s0), xt, 0);   /* [K-1+T, C, B] */
		}
		ggml_tensor *win_orig = win;   /* (the new state is a part of it) */
		if (cuda) {   /* ggml-cuda's ssm_conv takes the kernel sizes 3, 4, 5, 9 and 15 only (and asserts on the others, supports_op says yes): a kernel of fewer taps is made one of the next such size by zero taps in front (the window in front likewise: the same sums) */
			int64_t K = wf->ne[0], kp = K <= 3 ? 3 : K <= 5 ? K : K <= 9 ? 9 : K <= 15 ? 15 : K;
			if (kp != K && kp - K <= K && kp - K <= win->ne[0]) {
				ggml_tensor *zw = ggml_scale(g, ggml_cont(g, ggml_view_3d(g, win, kp - K, C, B, win->nb[1], win->nb[2], 0)), 0.0f);
				ggml_tensor *zk = ggml_scale(g, ggml_cont(g, ggml_view_2d(g, wf, kp - K, C, wf->nb[1], 0)), 0.0f);
				win = ggml_concat(g, zw, win, 0);
				wf = ggml_concat(g, zk, wf, 0);
			}
		}
		ggml_tensor *y = runs(ggml_ssm_conv(g, win, wf));   /* [C, T, B] */
		if (!y) {   /* (ggml-cuda's kernel takes other shapes): the taps as products and sums, in Float32 */
			int64_t K = wf->ne[0];
			for (int64_t j = 0; j < K; j++) {
				ggml_tensor *xj = ggml_view_3d(g, win, T, C, B, win->nb[1], win->nb[2], (size_t)j * win->nb[0]);   /* [T, C, B] */
				ggml_tensor *wj = ggml_view_2d(g, wf, 1, C, wf->nb[1], (size_t)j * wf->nb[0]);   /* [1, C] */
				ggml_tensor *term = ggml_mul(g, ggml_cont(g, xj), ggml_reshape_3d(g, ggml_cont(g, wj), 1, C, 1));
				y = y ? ggml_add(g, y, term) : term;
			}
			y = copy(ggml_permute(g, y, 1, 0, 2, 3));   /* [T, C, B] -> [C, T, B] */
		}
		if (attr_i(s, "silu", 0)) y = ggml_silu(g, y);
		ggml_tensor *wv = win_own ? win_own : win_orig;
		ggml_tensor *ns = ggml_cont(g, ggml_view_3d(g, wv, K1, C, B, wv->nb[1], wv->nb[2], (size_t)T * wv->nb[0]));
		res[i] = { { as_dt(y, xs.dtype), xs.dtype }, { as_dt(ns, ss.dtype), ss.dtype } };
		return true;
	}
	case SKOP_SSM_SCAN: {   /* ggml_ssm_scan over a state [B, H, P, N] taken as the pool of B rows (ids 0 .. B-1): its result is y then the new states, flat */
		const sk_step &xs = st(0), &ss = st(5), &bs = st(3);
		const int64_t Bn = xs.dims[0], T = xs.dims[1], H = xs.dims[2], P = xs.dims[3], N = ss.dims[3], G = bs.dims[2];
		auto plain = [&](ggml_tensor *t) { return t->nb[0] == ggml_element_size(t) && t->nb[1] == t->ne[0] * t->nb[0] ? t : ggml_cont(g, t); };   /* (what ggml_ssm_scan asserts of x, B, C) */
		ggml_tensor *x = plain(f32(O(0).t)), *dtt = f32(cont(O(1).t)), *A = ggml_reshape_2d(g, f32(cont(O(2).t)), 1, H), *Bm = plain(f32(O(3).t)), *Cm = plain(f32(O(4).t)), *s0 = f32(cont(O(5).t));
		(void)G;
		ggml_tensor *ids = ggml_cast(g, ggml_arange(g, 0.0f, (float)Bn, 1.0f), GGML_TYPE_I32);
		ggml_tensor *r = runs(ggml_ssm_scan(g, s0, x, ggml_reshape_3d(g, dtt, H, T, Bn), A, Bm, Cm, ids
#ifdef SKEIN_GGML_SSM_SCAN_K
				, 1   /* (ggml 1.0: the states kept for a rollback: only the last) */
#endif
				));
		if (!r) return false;
		const size_t e = sizeof(float);
		ggml_tensor *y = ggml_view_4d(g, r, P, H, T, Bn, P * e, P * H * e, P * H * T * e, 0);
		ggml_tensor *ns = ggml_view_4d(g, r, N, P, H, Bn, N * e, N * P * e, N * P * H * e, (size_t)(P * H * T * Bn) * e);
		res[i] = { { y, SK_FLOAT32 }, { ns, SK_FLOAT32 } };
		return true;
	}
	case SKOP_CONV2D: {
		const sk_step &xs = st(0), &ws = st(1);
		const int64_t N = xs.dims[0], C = xs.dims[1], H = xs.dims[2], W = xs.dims[3], Oc = ws.dims[0], KH = ws.dims[2], KW = ws.dims[3], Ho = s.dims[2], Wo = s.dims[3];
		const int64_t sh = attr_i(s, "stride_h", 1), sw = attr_i(s, "stride_w", 1), ph = attr_i(s, "pad_h", 0), pw = attr_i(s, "pad_w", 0), dh = attr_i(s, "dilation_h", 1), dw = attr_i(s, "dilation_w", 1);
		const int64_t K = C * KH * KW, M = Ho * Wo;
		(void)H; (void)W;   /* (read by the own kernels only: a build without them) */
		ggml_tensor *x = f32(cont(O(0).t)), *bias = s.noperands > 2 ? f32(cont(O(2).t)) : nullptr;
		const int prec = sk_step_precision(p, &s);
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (cuda && pl->vis_conv) {
			/* the weight as the kernel multiplies it: a captured Float16 or BFloat16 tensor as it is (through its widening cast), where the
			 * precision allows the activation rounded to it (Float16: 'high', BFloat16: 'medium', as the products of such weights); a captured
			 * Float32 one at 'medium' rounded to BFloat16 once, when the plan is made */
			int32_t wk = s.operands[1];
			if (p->steps[wk].kind == SK_STEP_OP && p->steps[wk].op == SKOP_CAST && p->steps[wk].dtype == SK_FLOAT32 && p->steps[p->steps[wk].operands[0]].kind == SK_STEP_PARAM) wk = p->steps[wk].operands[0];
			const sk_step &src = p->steps[wk];
			ggml_tensor *w16 = nullptr;
			int wtype = -1;
			bool packed = false;
			if (src.kind == SK_STEP_PARAM) {
				ggml_tensor *held = v[wk].t;
				const uint8_t *b = param_bytes(p, wk);
				if (src.dtype == SK_FLOAT16 && prec <= SK_PRECISION_HIGH && held && held->type == GGML_TYPE_F16) wtype = VIS_W_F16;
				else if (src.dtype == SK_BFLOAT16 && prec <= SK_PRECISION_MEDIUM && held && held->type == GGML_TYPE_BF16) wtype = VIS_W_BF16;
				else if (src.dtype == SK_FLOAT32 && prec <= SK_PRECISION_MEDIUM && (b || check)) wtype = VIS_W_BF16;
				/* which kernel, by the shape: the implicit one (no staged columns) for kernels above 1 x 1 with at least 1024 output positions
				 * a sample and no more output channels than positions. A 1 x 1 convolution is a product as it is; with few positions, or with a
				 * weight matrix larger than the columns', the staged product is cuBLAS's on large matrices and the columns a small part of it
				 * (measured over Stable Diffusion's shapes, plugins/ggml/NOTES.md). Option conv2d_kernel = implicit | gemm says which */
				packed = wtype >= 0 && (b || check) && skein_vision_conv_implicit(KH, KW, sh, sw, dh, dw) && pl->vis_conv_kind != 1
					&& (pl->vis_conv_kind == 2 || (M >= 1024 && Oc <= M && KH * KW > 1));
				if (!check && wtype >= 0) (packed ? pl->conv_implicit : pl->conv_staged)++;   /* (round 99: the rule's outcome, in g_plan_info's kernels) */
				if (packed) {
					const int64_t T = KH * KW, CB = (C + 15) / 16, Op = (Oc + 63) / 64 * 64, ne[4] = { 16, T, CB, Op };
					const int sdt = src.dtype, wt = wtype;
					char key[64]; snprintf(key, sizeof key, "cvp%d:%p", wt, (const void *)b);
					HostFill f;
					if (!have_weight(GGML_TYPE_I16, ne, key)) f = [=](uint8_t *d) {
						memset(d, 0, (size_t)(Op * CB * T * 16) * 2);
						par_for(Oc, 1, [&](int64_t lo, int64_t hi) {
							for (int64_t o = lo; o < hi; o++) for (int64_t c = 0; c < C; c++) for (int64_t tp = 0; tp < T; tp++) {
								const uint8_t *sp = b + (size_t)((o * C + c) * T + tp) * (sdt == SK_FLOAT32 ? 4 : 2);
								uint16_t hv;
								if (sdt == SK_FLOAT32) { float fv; memcpy(&fv, sp, 4); const ggml_bf16_t bv = ggml_fp32_to_bf16(fv); memcpy(&hv, &bv, 2); }
								else memcpy(&hv, sp, 2);
								memcpy(d + (size_t)(((o * CB + c / 16) * T + tp) * 16 + c % 16) * 2, &hv, 2);
							}
						}, C * T);
					};
					w16 = host_weight(GGML_TYPE_I16, ne, std::move(f), key);
				} else if (wtype >= 0 && src.dtype != SK_FLOAT32) w16 = cont(held);   /* (the model's Float16 or BFloat16 weight as it is) */
				else if (wtype == VIS_W_BF16) {
					const int64_t n = Oc * K, ne[4] = { KW, KH, C, Oc };
					char key[48]; snprintf(key, sizeof key, "bf16:%p", (const void *)b);
					HostFill f;
					if (!have_weight(GGML_TYPE_BF16, ne, key)) f = [n, b](uint8_t *d) { par_for(n, 4096, [&](int64_t lo, int64_t hi) {
						for (int64_t q = lo; q < hi; q++) { float fv; memcpy(&fv, b + 4 * q, 4); const ggml_bf16_t hv = ggml_fp32_to_bf16(fv); memcpy(d + 2 * q, &hv, 2); }
					}); };
					w16 = host_weight(GGML_TYPE_BF16, ne, std::move(f), key);
				}
			}
			/* (widen round 11) a Float32 weight that is no captured tensor (a training step's: an input of the step) or one above 'medium': the staged
			 * columns in Float32 and cuBLAS's product (TF32 where the device's Float32 products are, else Float32), written in conv2d's layout. ggml's
			 * im2col and product made the result [O, Wo Ho N] and copied it into [Wo, Ho, O, N] (ResNet-50's step: a transpose per convolution) */
			/* (widen round 13) at 'medium' and below such a weight rounded to BFloat16 in the graph and the columns staged in BFloat16 (the precision's
			 * contract: BFloat16 operands, Float32 sums, as the products of activations there): a training step's convolutions as autocast computes
			 * them, its weights kept in Float32 */
			if (!w16 && xs.dtype == SK_FLOAT32 && ws.dtype == SK_FLOAT32) {
				if (prec <= SK_PRECISION_MEDIUM) { w16 = ggml_cast(g, f32(cont(O(1).t)), GGML_TYPE_BF16); wtype = VIS_W_BF16; if (!check) pl->conv_bf16++; }
				else { w16 = f32(cont(O(1).t)); wtype = VIS_W_F32; }
				packed = false;
				if (!check) pl->conv_staged++;
			}
			if (w16) {
				VisOp op;
				op.kind = VIS_CONV2D; op.N = N; op.C = C; op.H = H; op.W = W; op.O = Oc; op.KH = KH; op.KW = KW; op.sh = sh; op.sw = sw; op.ph = ph; op.pw = pw; op.dh = dh; op.dw = dw;
				op.Ho = Ho; op.Wo = Wo; op.wtype = wtype; op.bias = bias != nullptr; op.packed = packed; op.exact = wtype == VIS_W_F32 && prec > prod_prec;
				pl->vis_ops.push_back(op);
				pl->own_ops = true;
				ggml_tensor *args[3] = { x, w16, bias };
				ggml_tensor *r = ggml_custom_4d(g, GGML_TYPE_F32, Wo, Ho, Oc, N, args, bias ? 3 : 2, own_op_cpu, 1, &pl->vis_ops.back());
				v[i] = { as_dt(r, s.dtype), s.dtype };
				return true;
			}
		}
#endif
		{   /* ggml's operations: the columns (im2col, Float32) times the weight, a Float32 product at the step's precision as matmul's */
			ggml_tensor *wf = f32(cont(O(1).t));   /* ggml's [KW, KH, C, O] */
			ggml_tensor *col = runs(ggml_im2col(g, wf, x, (int)sw, (int)sh, (int)pw, (int)ph, (int)dw, (int)dh, true, GGML_TYPE_F32));   /* [K, Wo, Ho, N] */
			if (!col) return no("conv2d: no im2col on this device");
			ggml_tensor *x2 = bindable(ggml_reshape_2d(g, col, K, M * N)), *w2 = bindable(ggml_reshape_2d(g, wf, K, Oc));
			const bool f32s = xs.dtype == SK_FLOAT32 && ws.dtype == SK_FLOAT32;
			const bool exact = f32s && M * N > 1 && prec > prod_prec && (prod_prec == SK_PRECISION_HIGH || (chunk_rows && prec >= SK_PRECISION_HIGH));
			ggml_tensor *r;
			if (exact) r = mul_mat_exact(w2, x2);
			else r = scaled_mm(w2, x2, [&](ggml_tensor *w, ggml_tensor *x) { ggml_tensor *m = ggml_mul_mat(g, w, x); ggml_mul_mat_set_prec(m, GGML_PREC_F32); return m; });   /* (per output position, the im2col's rows) */
			r = copy(ggml_permute(g, ggml_reshape_4d(g, r, Oc, Wo, Ho, N), 2, 0, 1, 3));   /* [O, Wo, Ho, N] -> [Wo, Ho, O, N] */
			if (bias) r = ggml_add(g, r, ggml_reshape_4d(g, bias, 1, 1, Oc, 1));
			v[i] = { as_dt(r, s.dtype), s.dtype };
			return true;
		}
	}
	case SKOP_BATCH_NORM: case SKOP_BATCH_NORM_GRAD: {   /* (widen round 11) the batch's statistics per channel. batch_norm: x [N, C, ...], weight, bias -> y, mean, var;
	                                                     * batch_norm_grad: dy, x, weight, bias -> dx, dweight, dbias. The decomposition (skein-std's batch norm
	                                                     * before) was about ten passes over the activation forward and more backward: ResNet-50's step spent
	                                                     * about 120 ms of 460 in batch norm's broadcast passes */
		const bool fwd = s.op == SKOP_BATCH_NORM;
		const sk_step &xs = st(fwd ? 0 : 1);
		const int64_t N = xs.dims[0], C = xs.dims[1], S = (xs.ndim > 2 ? xs.dims[2] : 1) * (xs.ndim > 3 ? xs.dims[3] : 1), M = N * S;
		const float eps = (float)attr_f(s, "eps", 1e-5);
		const uint32_t xo = fwd ? 0 : 1;
		int64_t xne0[4];
		ne_of(xs, xne0);
		ggml_tensor *x = ggml_reshape_3d(g, f32(cont(O(xo).t)), S, C, N);
		ggml_tensor *w = s.noperands > xo + 1 ? f32(cont(O(xo + 1).t)) : nullptr, *bb = fwd && s.noperands > 2 ? f32(cont(O(2).t)) : nullptr;
		ggml_tensor *dy = fwd ? nullptr : ggml_reshape_3d(g, f32(cont(O(0).t)), S, C, N);
		auto chan_sum = [&](ggml_tensor *t) {   /* [S, C, N] -> [C]: the rows of S where they lie, then N */
			ggml_tensor *r = ggml_reshape_2d(g, ggml_sum_rows(g, t), C, N);
			if (N > 1) r = ggml_sum_rows(g, ggml_cont(g, ggml_transpose(g, r)));
			return ggml_reshape_1d(g, r, C);
		};
		ggml_tensor *mean = nullptr, *var = nullptr;
		if (!fwd) for (uint32_t f = 0; f < i && !mean; f++) {   /* the statistics of the batch_norm this is the gradient of, when the program has it */
			const sk_step &fs = p->steps[f];
			if (fs.kind == SK_STEP_OP && fs.op == SKOP_BATCH_NORM && fs.operands[0] == s.operands[1] && attr_f(fs, "eps", 1e-5) == attr_f(s, "eps", 1e-5) && f < res.size() && res[f].size() == 3 && res[f][1].t && res[f][1].t->type == GGML_TYPE_F32)
				{ mean = res[f][1].t; var = res[f][2].t; }
		}
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (cuda && pl->vis_bn) {
			VisOp op;
			op.kind = fwd ? VIS_BATCH_NORM : VIS_BATCH_NORM_GRAD; op.N = N; op.C = C; op.S = S; op.eps = eps; op.weight = w != nullptr; op.bias = bb != nullptr;
			pl->vis_ops.push_back(op);
			pl->own_ops = true;
			const size_t f = sizeof(float);
			if (fwd) {
				ggml_tensor *args[3] = { x, w, bb };
				ggml_tensor *r = ggml_custom_4d(g, GGML_TYPE_F32, M * C + 2 * C, 1, 1, 1, args, bb ? 3 : w ? 2 : 1, own_op_cpu, 1, &pl->vis_ops.back());   /* [y | mean | var] */
				res[i] = { { as_dt(shaped(ggml_view_3d(g, r, S, C, N, S * f, S * C * f, 0), xne0), xs.dtype), xs.dtype },
				           { ggml_view_1d(g, r, C, M * C * f), SK_FLOAT32 }, { ggml_view_1d(g, r, C, (M * C + C) * f), SK_FLOAT32 } };
				return true;
			}
			if (!mean) { mean = ggml_scale(g, chan_sum(x), 1.0f / (float)M); var = ggml_scale(g, chan_sum(ggml_sqr(g, ggml_sub(g, x, ggml_reshape_3d(g, mean, 1, C, 1)))), 1.0f / (float)M); }
			ggml_tensor *args[5] = { dy, x, w, mean, var };
			ggml_tensor *r = ggml_custom_4d(g, GGML_TYPE_F32, M * C + 2 * C, 1, 1, 1, args, 5, own_op_cpu, 1, &pl->vis_ops.back());   /* [dx | dweight | dbias] */
			const int dxt = p->steps[s.operands[1]].dtype, dwt = p->steps[s.operands[2]].dtype, dbt = p->steps[s.operands[3]].dtype;
			int64_t xne[4];
			ne_of(p->steps[s.operands[1]], xne);
			res[i] = { { as_dt(shaped(ggml_view_3d(g, r, S, C, N, S * f, S * C * f, 0), xne), dxt), dxt },
			           { as_dt(ggml_view_1d(g, r, C, M * C * f), dwt), dwt }, { as_dt(ggml_view_1d(g, r, C, (M * C + C) * f), dbt), dbt } };
			return true;
		}
#endif
		if (!mean) mean = ggml_scale(g, chan_sum(x), 1.0f / (float)M);
		ggml_tensor *cen = ggml_sub(g, x, ggml_reshape_3d(g, mean, 1, C, 1));
		if (!var) var = ggml_scale(g, chan_sum(ggml_sqr(g, cen)), 1.0f / (float)M);
		int64_t one[4] = { C, 1, 1, 1 };
		ggml_tensor *rstd = ggml_div(g, filled(one, 1.0f), ggml_sqrt(g, ggml_scale_bias(g, var, 1.0f, eps)));   /* [C] */
		ggml_tensor *xhat = ggml_mul(g, cen, ggml_reshape_3d(g, rstd, 1, C, 1));
		if (fwd) {
			ggml_tensor *y = xhat;
			if (w) y = ggml_mul(g, y, ggml_reshape_3d(g, w, 1, C, 1));
			if (bb) y = ggml_add(g, y, ggml_reshape_3d(g, bb, 1, C, 1));
			res[i] = { { as_dt(shaped(y, xne0), xs.dtype), xs.dtype }, { mean, SK_FLOAT32 }, { var, SK_FLOAT32 } };
			return true;
		}
		ggml_tensor *db = chan_sum(dy), *dw = chan_sum(ggml_mul(g, dy, xhat));   /* [C] */
		ggml_tensor *t = ggml_sub(g, ggml_sub(g, dy, ggml_reshape_3d(g, ggml_scale(g, db, 1.0f / (float)M), 1, C, 1)), ggml_mul(g, xhat, ggml_reshape_3d(g, ggml_scale(g, dw, 1.0f / (float)M), 1, C, 1)));
		ggml_tensor *dx = ggml_mul(g, t, ggml_reshape_3d(g, ggml_mul(g, rstd, w), 1, C, 1));
		const int dxt = p->steps[s.operands[1]].dtype, dwt = p->steps[s.operands[2]].dtype, dbt = p->steps[s.operands[3]].dtype;
		int64_t xne[4];
		ne_of(p->steps[s.operands[1]], xne);
		res[i] = { { as_dt(shaped(dx, xne), dxt), dxt }, { as_dt(dw, dwt), dwt }, { as_dt(db, dbt), dbt } };
		return true;
	}
	case SKOP_CONV2D_GRAD: {   /* (widen round 11) dy [N, O, Ho, Wo], x [N, C, H, W], w [O, C, KH, KW]: dx = col2im(w^T dy), dw = dy im2col(x)^T. The gradient of
	                            * conv2d's decomposition (its reference, SKEIN_NO_CONV2D_GRAD=1) is KH KW strided slices of the padded x again, their concatenation
	                            * and as many slices of the gradient scattered back into zeros: ResNet-50's step spent most of its 0.46 s in those copies */
		const sk_step &ds = st(0), &xs = st(1), &ws = st(2);
		const int64_t N = xs.dims[0], C = xs.dims[1], H = xs.dims[2], W = xs.dims[3], Oc = ws.dims[0], KH = ws.dims[2], KW = ws.dims[3], Ho = ds.dims[2], Wo = ds.dims[3];
		const int64_t sh = attr_i(s, "stride_h", 1), sw = attr_i(s, "stride_w", 1), ph = attr_i(s, "pad_h", 0), pw = attr_i(s, "pad_w", 0), dh = attr_i(s, "dilation_h", 1), dw = attr_i(s, "dilation_w", 1);
		const int64_t K = C * KH * KW, M = Ho * Wo;
		const int rdx = p->steps[s.operands[1]].dtype, rdw = p->steps[s.operands[2]].dtype;
		ggml_tensor *dy = f32(cont(O(0).t)), *x = f32(cont(O(1).t)), *wf = f32(cont(O(2).t));
		const bool exact = sk_step_precision(p, &s) > prod_prec;   /* (above what the device's Float32 products give: Float32 sums of Float32 products, not TF32) */
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* (option conv2d_grad_kernel=off: ggml's operations where they have it. ggml-cuda has CONV_TRANSPOSE_2D, which takes one stride and no dilation, and no
		 * IM2COL_BACK: the cases beyond that keep vision.cu's kernels, which the claim above promises every CUDA device (they were an error on black's RTX PRO 6000) */
		if (cuda && (pl->vis_conv_grad || sh != sw || dh != 1 || dw != 1)) {
			VisOp op;
			op.kind = VIS_CONV2D_GRAD; op.N = N; op.C = C; op.H = H; op.W = W; op.O = Oc; op.KH = KH; op.KW = KW; op.sh = sh; op.sw = sw; op.ph = ph; op.pw = pw; op.dh = dh; op.dw = dw;
			op.Ho = Ho; op.Wo = Wo; op.exact = exact;
			op.half = sk_step_precision(p, &s) <= SK_PRECISION_MEDIUM;   /* (widen round 13: conv2d's, above) */
			if (op.half && !check) pl->conv_bf16++;
			pl->vis_ops.push_back(op);
			pl->own_ops = true;
			ggml_tensor *args[3] = { dy, x, op.half ? ggml_cast(g, wf, GGML_TYPE_BF16) : wf };
			const int64_t nx = N * C * H * W;
			ggml_tensor *r = ggml_custom_4d(g, GGML_TYPE_F32, nx + Oc * K, 1, 1, 1, args, 3, own_op_cpu, 1, &pl->vis_ops.back());   /* [dx | dw] */
			const size_t f = sizeof(float);
			res[i] = { { as_dt(ggml_view_4d(g, r, W, H, C, N, W * f, H * W * f, C * H * W * f, 0), rdx), rdx },
			           { as_dt(ggml_view_4d(g, r, KW, KH, C, Oc, KW * f, KH * KW * f, C * KH * KW * f, nx * f), rdw), rdw } };
			return true;
		}
#endif
		/* (ggml's operations: the products at the step's precision, as matmul's: on a device whose Float32 products are TF32 (the RTX PRO 6000's ggml-cuda), 'highest'
		 * is mul_mat_exact()'s three products; they were plain ones, 3e-4 of the absolute sum off at 'highest' (conv2d_grad.phpt, conv2d_grad_kernel=off, "wide")) */
		const int gprec = sk_step_precision(p, &s);
		const bool exact_mm = exact && (prod_prec == SK_PRECISION_HIGH || (chunk_rows && gprec >= SK_PRECISION_HIGH));
		auto prod = [&](ggml_tensor *w, ggml_tensor *v) { return exact_mm ? mul_mat_exact(w, v) : ggml_mul_mat(g, w, v); };
		ggml_tensor *col = runs(ggml_im2col(g, wf, x, (int)sw, (int)sh, (int)pw, (int)ph, (int)dw, (int)dh, true, GGML_TYPE_F32));   /* [K, Wo, Ho, N] */
		if (!col) return no("conv2d_grad: no im2col on this device");
		ggml_tensor *dy3 = ggml_reshape_3d(g, dy, M, Oc, N);
		ggml_tensor *colt = ggml_reshape_2d(g, ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, col, K, M, N), 2, 0, 1, 3)), M * N, K);   /* [M N, K] */
		ggml_tensor *dyt = ggml_reshape_2d(g, ggml_cont(g, ggml_permute(g, dy3, 0, 2, 1, 3)), M * N, Oc);   /* [M N, O] */
		ggml_tensor *dwt = prod(colt, dyt);   /* [K, O] */
		if (!exact_mm) ggml_mul_mat_set_prec(dwt, GGML_PREC_F32);
		ggml_tensor *wt = ggml_cont(g, ggml_transpose(g, ggml_reshape_2d(g, wf, K, Oc)));   /* [O, K] */
		ggml_tensor *dyo = ggml_reshape_2d(g, ggml_cont(g, ggml_permute(g, dy3, 1, 0, 2, 3)), Oc, M * N);   /* [O, M N] */
		ggml_tensor *dcol = prod(wt, dyo);   /* [K, M N]: the columns' gradient */
		if (!exact_mm) ggml_mul_mat_set_prec(dcol, GGML_PREC_F32);
		ggml_tensor *dx = nullptr;
		if (!cpu && sh == sw && dh == 1 && dw == 1) {   /* (devices without IM2COL_BACK) the transposed convolution of dy, cropped to x (zeros where the forward dropped rows or columns).
			 * One sample at a time (widen round 12): ggml-metal's CONV_TRANSPOSE_2D of a batch was wrong past the first sample (1.4 of the largest off,
			 * tests/ggml/grad.phpt's conv2d); the samples' results joined pairwise */
			std::vector<ggml_tensor *> parts;
			for (int64_t n = 0; n < N; n++) {
				ggml_tensor *dyn = ggml_view_4d(g, dy, Wo, Ho, Oc, 1, dy->nb[1], dy->nb[2], dy->nb[3], (size_t)n * dy->nb[3]);
				ggml_tensor *full = runs(ggml_conv_transpose_2d_p0(g, wf, dyn, (int)sh));
				const int64_t wc = full ? std::min(W, full->ne[0] - pw) : 0, hc = full ? std::min(H, full->ne[1] - ph) : 0;
				if (wc <= 0 || hc <= 0) { parts.clear(); break; }
				ggml_tensor *d = ggml_cont(g, ggml_view_4d(g, full, wc, hc, C, 1, full->nb[1], full->nb[2], full->nb[3], (size_t)ph * full->nb[1] + (size_t)pw * full->nb[0]));
				parts.push_back(wc < W || hc < H ? ggml_pad(g, d, (int)(W - wc), (int)(H - hc), 0, 0) : d);
			}
			while (parts.size() > 1) {
				std::vector<ggml_tensor *> up;
				for (size_t k = 0; k < parts.size(); k += 2) up.push_back(k + 1 < parts.size() ? ggml_concat(g, parts[k], parts[k + 1], 3) : parts[k]);
				parts.swap(up);
			}
			if (!parts.empty()) dx = parts[0];
		}
		if (!dx) {
			int64_t xne[4] = { W, H, C, N };   /* (ggml's own use and ggml-cpu: the gradient first, then the kernel; ggml.h names them the other way) */
			dx = runs(ggml_im2col_back(g, ggml_reshape_4d(g, dcol, K, Wo, Ho, N), wf, xne, (int)sw, (int)sh, (int)pw, (int)ph, (int)dw, (int)dh, true));
		}
		if (!dx) return no("conv2d_grad: no im2col_back on this device (its decomposition)");
		res[i] = { { as_dt(dx, rdx), rdx }, { as_dt(ggml_reshape_4d(g, dwt, KW, KH, C, Oc), rdw), rdw } };
		return true;
	}
	case SKOP_LAYER_NORM: {
		const sk_step &xs = st(0);
		const int64_t D = xs.dims[xs.ndim - 1];
		int64_t rows = 1;
		for (int a = 0; a + 1 < xs.ndim; a++) rows *= xs.dims[a];
		const float eps = (float)attr_f(s, "eps", 1e-5);
		ggml_tensor *x = f32(cont(O(0).t));
		ggml_tensor *wv = s.noperands > 1 ? f32(cont(O(1).t)) : nullptr, *bv = s.noperands > 2 ? f32(cont(O(2).t)) : nullptr;
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (cuda && pl->vis_norm) {
			VisOp op;
			op.kind = VIS_LAYER_NORM; op.N = rows; op.D = D; op.eps = eps; op.weight = wv != nullptr; op.bias = bv != nullptr;
			pl->vis_ops.push_back(op);
			pl->own_ops = true;
			ggml_tensor *args[3] = { x, wv, bv };
			ggml_tensor *r = ggml_custom_4d(g, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3], args, bv ? 3 : wv ? 2 : 1, own_op_cpu, 1, &pl->vis_ops.back());
			v[i] = { as_dt(r, s.dtype), s.dtype };
			return true;
		}
#endif
		{   /* the decomposition in ggml's operations (rows along ggml's first axis) */
			ggml_tensor *cen = ggml_sub(g, x, ggml_scale(g, ggml_sum_rows(g, x), 1.0f / (float)D));
			ggml_tensor *var = ggml_scale(g, ggml_sum_rows(g, ggml_sqr(g, cen)), 1.0f / (float)D);
			ggml_tensor *r = ggml_div(g, cen, ggml_sqrt(g, ggml_scale_bias(g, var, 1.0f, eps)));
			if (wv) r = ggml_mul(g, r, wv);
			if (bv) r = ggml_add(g, r, bv);
			v[i] = { as_dt(r, s.dtype), s.dtype };
			return true;
		}
	}
	case SKOP_GROUP_NORM: {
		const sk_step &xs = st(0);
		const int64_t N = xs.dims[0], C = xs.dims[1], G = attr_i(s, "groups", 1);
		int64_t S = 1;
		for (int a = 2; a < xs.ndim; a++) S *= xs.dims[a];
		const float eps = (float)attr_f(s, "eps", 1e-5);
		ggml_tensor *x = f32(cont(O(0).t));
		ggml_tensor *wv = s.noperands > 1 ? f32(cont(O(1).t)) : nullptr, *bv = s.noperands > 2 ? f32(cont(O(2).t)) : nullptr;
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (cuda && pl->vis_norm) {
			VisOp op;
			op.kind = VIS_GROUP_NORM; op.N = N; op.C = C; op.S = S; op.G = G; op.eps = eps; op.weight = wv != nullptr; op.bias = bv != nullptr;
			pl->vis_ops.push_back(op);
			pl->own_ops = true;
			ggml_tensor *args[3] = { x, wv, bv };
			ggml_tensor *r = ggml_custom_4d(g, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3], args, bv ? 3 : wv ? 2 : 1, own_op_cpu, 1, &pl->vis_ops.back());
			v[i] = { as_dt(r, s.dtype), s.dtype };
			return true;
		}
#endif
		{   /* the decomposition in ggml's operations: a group's values as a row (ggml's first axis), its mean, its centred mean of squares */
			const int64_t per = C / G * S;
			ggml_tensor *h = ggml_reshape_2d(g, x, per, G * N);
			ggml_tensor *cen = ggml_sub(g, h, ggml_scale(g, ggml_sum_rows(g, h), 1.0f / (float)per));
			ggml_tensor *var = ggml_scale(g, ggml_sum_rows(g, ggml_sqr(g, cen)), 1.0f / (float)per);
			ggml_tensor *r = ggml_div(g, cen, ggml_sqrt(g, ggml_scale_bias(g, var, 1.0f, eps)));
			r = ggml_reshape_4d(g, r, x->ne[0], x->ne[1], x->ne[2], x->ne[3]);
			int64_t wne[4] = { 1, 1, 1, 1 };
			wne[xs.ndim - 2] = C;   /* (the channels: axis 1 of ours, ndim - 2 of ggml's) */
			if (wv) r = ggml_mul(g, r, ggml_reshape_4d(g, wv, wne[0], wne[1], wne[2], wne[3]));
			if (bv) r = ggml_add(g, r, ggml_reshape_4d(g, bv, wne[0], wne[1], wne[2], wne[3]));
			v[i] = { as_dt(r, s.dtype), s.dtype };
			return true;
		}
	}
	case SKOP_SILU:
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* silu(group_norm(x)) read by nothing else: one kernel (the norm's last pass applies it) */
		if (st(0).kind == SK_STEP_OP && st(0).op == SKOP_GROUP_NORM && uses[s.operands[0]] == 1 && O(0).t && own_op(O(0).t) && s.dtype == st(0).dtype)
			for (VisOp &op : pl->vis_ops) if ((const void *)&op == custom_params(O(0).t).userdata && op.kind == VIS_GROUP_NORM && !op.silu) {
				op.silu = true;
				v[i] = O(0);
				return true;
			}
#endif
		v[i] = { un(s.dtype, O(0).t, [&](ggml_tensor *x) { return ggml_silu(g, x); }), s.dtype };
		/* (widen round 6) a Float16 or BFloat16 silu under prefer 'accuracy' (no fused kernels): marked an output, which ggml never fuses, so
		 * that the device does not take it with the product that reads it (ggml-cuda's UNARY + MUL kernel, and ggml-vulkan's since ggml 1.0,
		 * keep the silu unrounded) */
		if (p->fused_kernels <= 0 && (s.dtype == SK_FLOAT16 || s.dtype == SK_BFLOAT16) && v[i].t->op == GGML_OP_UNARY) ggml_set_output(v[i].t);
		return true;
	case SKOP_CLAMP:   /* (archs round 7, gpt-oss's SwiGLU limits) one kernel on a copy (ggml_clamp is in place) */
		{
			ggml_tensor *x = f32(cont(O(0).t));
			/* (ggml_clamp is in place: on the operand itself where this is its only reader and it is a computed value of this plan, else on a copy) */
			const sk_step &xs = st(0);
			const bool mine = xs.kind == SK_STEP_OP && uses[s.operands[0]] == 1 && x == O(0).t && x->op != GGML_OP_NONE && x->op != GGML_OP_VIEW && x->op != GGML_OP_RESHAPE && x->op != GGML_OP_PERMUTE;
			v[i] = { as_dt(ggml_clamp(g, mine ? x : ggml_scale(g, x, 1.0f), (float)attr_f(s, "min", -INFINITY), (float)attr_f(s, "max", INFINITY)), s.dtype), s.dtype };
		}
		return true;
	case SKOP_GELU: case SKOP_SOFTMAX: {
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* (compiler 4, autocast) gelu of a BFloat16 value, or into one, on ggml-cuda: the plugin's kernel reads and writes BFloat16 as it is */
		if (cuda && s.op == SKOP_GELU && (O(0).t->type == GGML_TYPE_BF16 || s.dtype == SK_BFLOAT16) && (O(0).t->type == GGML_TYPE_BF16 || O(0).t->type == GGML_TYPE_F32)) {
			ggml_tensor *x = cont(O(0).t);
			VisOp op;
			op.kind = VIS_GELU; op.N = ggml_nelements(x); op.tanh_form = attr_i(s, "approximate", 0) != 0;
			op.io16 = (x->type == GGML_TYPE_BF16 ? 2 : 0) | (s.dtype == SK_BFLOAT16 ? 4 : 0);
			pl->vis_ops.push_back(op);
			pl->own_ops = true;
			ggml_tensor *args[1] = { x };
			ggml_tensor *r = ggml_custom_4d(g, s.dtype == SK_BFLOAT16 ? GGML_TYPE_BF16 : GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3], args, 1, own_op_cpu, 1, &pl->vis_ops.back());
			v[i] = { s.dtype == SK_BFLOAT16 ? r : as_dt(r, s.dtype), s.dtype };
			return true;
		}
#endif
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* (compiler 4) softmax on ggml-cuda: the plugin's kernel (vis_softmax), with what made its operand in its prologue where that is
		 * ((x s) + m): a sum with an addend broadcast over the rows (a mask), a product with one value (a scale), a widening of BFloat16 (each
		 * optional, in that order from the outside in); x read as it is, the result in the step's dtype. The passes that made the operand are left
		 * to their other readers or to none. An attention written out (the chess model's looks layer) ran five passes over its scores for this */
		bool sm_grad = false;   /* (a gradient of this softmax from its result: the plugin's kernel keeps the rows' max and sum for it, y not held) */
		uint32_t sm_gi = 0;
		if (cuda && s.op == SKOP_SOFTMAX)
			for (uint32_t j = (uint32_t)i + 1; j < p->nsteps && !sm_grad; j++) {
				const sk_step &u = p->steps[j];
				sm_grad = u.kind == SK_STEP_OP && u.op == SKOP_SOFTMAX_GRAD && u.noperands == 2 && u.operands[1] == (int32_t)i && attr_i(u, "of_output", 0);
				if (sm_grad) sm_gi = j;
			}
		if (cuda && s.op == SKOP_SOFTMAX && tl_own_steps && sm_grad) {
			/* (asked for its own steps, in a training step: the softmax, and the mask's sum, the scale's product and the widening that make its
			 * operand (the prologue's), so that fusion leaves them. A generated kernel took the first looks layer's sum with its mask, the mask
			 * computed in the step too: the scores written in Float32, that layer's BFloat16 scores lost, 0.16 GB more held; and where fusion
			 * is not measured its cost model gave the softmax with its prologue to a generated kernel, y then held for the gradient) */
			own_step((int32_t)i);
			/* (compiler 4) and the gradient, with the widening of its dy: the plugin's kernel recomputes y from x and the statistics
			 * (vis_softmax_grad), dy read as BFloat16. Once fusion's memory rule counted casts, a generated kernel took the widening and the
			 * gradient (measured as fast as its operations), y was held for it: the chess step 150 -> 182 ms, 8.2 -> 10.2 GB of working memory */
			own_step((int32_t)sm_gi);
			{
				const int32_t d = p->steps[sm_gi].operands[0];
				if (d >= 0 && p->steps[d].kind == SK_STEP_OP && p->steps[d].op == SKOP_CAST && p->steps[d].dtype == SK_FLOAT32 && p->steps[p->steps[d].operands[0]].dtype == SK_BFLOAT16 && uses[d] == 1) own_step(d);
			}
			auto same = [&](int32_t a, int32_t b) { const sk_step &x = p->steps[a], &y = p->steps[b]; if (x.ndim != y.ndim) return false; for (int d = 0; d < x.ndim; d++) if (x.dims[d] != y.dims[d]) return false; return true; };
			auto single = [&](int32_t a) { const sk_step &x = p->steps[a]; int64_t n = 1; for (int d = 0; d < x.ndim; d++) n *= x.dims[d]; return x.ndim >= 0 && n == 1; };
			auto isop = [&](int32_t k, int op) { return k >= 0 && p->steps[k].kind == SK_STEP_OP && p->steps[k].op == op; };
			int32_t x = s.operands[0];
			if (isop(x, SKOP_ADD) && uses[x] == 1) {
				const sk_step &a = p->steps[x];
				int32_t in = same(a.operands[0], x) && !same(a.operands[1], x) ? a.operands[0] : same(a.operands[1], x) && !same(a.operands[0], x) ? a.operands[1] : -1;
				if (in >= 0) { own_step(x); x = in; }
			}
			if (isop(x, SKOP_MUL) && uses[x] == 1) {
				const sk_step &a = p->steps[x];
				int32_t in = single(a.operands[1]) && same(a.operands[0], x) ? a.operands[0] : single(a.operands[0]) && same(a.operands[1], x) ? a.operands[1] : -1;
				if (in >= 0) { own_step(x); x = in; }
			}
			if (isop(x, SKOP_CAST) && p->steps[x].dtype == SK_FLOAT32 && p->steps[p->steps[x].operands[0]].dtype == SK_BFLOAT16 && uses[x] == 1) own_step(x);
		}
		if (cuda && s.op == SKOP_SOFTMAX && (s.dtype == SK_FLOAT32 || s.dtype == SK_BFLOAT16) && O(0).t && ggml_is_contiguous(O(0).t)
			&& (O(0).t->type == GGML_TYPE_F32 || O(0).t->type == GGML_TYPE_BF16)) {
			ggml_tensor *x = O(0).t, *m = nullptr, *sc = nullptr;
			auto f16 = [](const ggml_tensor *t) { return t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_BF16; };
			if (x->op == GGML_OP_ADD && x->type == GGML_TYPE_F32)
				for (int j = 0; j < 2 && !m; j++) {
					ggml_tensor *a = x->src[j], *b = x->src[1 - j];
					if (a && b && ggml_are_same_shape(a, x) && ggml_is_contiguous(a) && !ggml_are_same_shape(b, x) && b->ne[0] == x->ne[0] && ggml_can_repeat(b, x)
						&& f16(b) && b->nb[0] == ggml_type_size(b->type)) { m = b; x = a; }
				}
			if (x->op == GGML_OP_MUL && x->type == GGML_TYPE_F32)
				for (int j = 0; j < 2 && !sc; j++) {
					ggml_tensor *a = x->src[j], *b = x->src[1 - j];
					if (a && b && ggml_are_same_shape(a, x) && ggml_is_contiguous(a) && ggml_nelements(b) == 1 && b->type == GGML_TYPE_F32 && ggml_nelements(a) > 1) { sc = b; x = a; }
				}
			if (x->type == GGML_TYPE_F32 && x->src[0] && x->src[0]->type == GGML_TYPE_BF16 && ggml_is_contiguous(x->src[0]) && ggml_nelements(x->src[0]) == ggml_nelements(x)) {
				bool widen = x->op == GGML_OP_CPY;
				if (own_op(x)) for (const VisOp &cv : pl->vis_ops) if ((const void *)&cv == custom_params(x).userdata) { widen = cv.kind == VIS_TO_F32; break; }
				if (widen) x = x->src[0];
			}
			if (ggml_is_contiguous(x)) {
				VisOp op;
				op.kind = VIS_SOFTMAX; op.C = x->ne[0]; op.N = ggml_nelements(x) / op.C;
				op.io16 = (x->type == GGML_TYPE_BF16 ? 2 : 0) | (s.dtype == SK_BFLOAT16 ? 4 : 0);
				op.sm_ne[0] = O(0).t->ne[1]; op.sm_ne[1] = O(0).t->ne[2];
				ggml_tensor *args[3] = { x, nullptr, nullptr };
				int na = 1;
				if (m) {
					op.sm_m = na; op.sm_m16 = m->type == GGML_TYPE_BF16;
					for (int d = 1; d < 4; d++) op.sm_ms[d - 1] = m->ne[d] == 1 ? 0 : (int64_t)(m->nb[d] / ggml_type_size(m->type));
					args[na++] = m;
				}
				if (sc) { op.sm_s = na; args[na++] = sc; }
				/* (a gradient of this softmax in the plan, from its result: the rows' max and 1 / sum kept for it, its y recomputed from x
				 * there, as torch.compile's backward does from the saved BFloat16 scores: y is not held for the backward) */
				bool rec = false;
				if (!check)
					for (uint32_t j = (uint32_t)i + 1; j < p->nsteps && !rec; j++) {
						const sk_step &u = p->steps[j];
						rec = u.kind == SK_STEP_OP && u.op == SKOP_SOFTMAX_GRAD && u.noperands == 2 && u.operands[1] == (int32_t)i && attr_i(u, "of_output", 0);
					}
				ggml_tensor *stt = nullptr;
				if (rec) { stt = ggml_new_tensor_1d(g, GGML_TYPE_F32, 2 * op.N); op.sm_st = na; args[na++] = stt; }
				/* (and where its readers are that gradient and casts to BFloat16 (autocast's, for the product with the values): the result
				 * written in BFloat16 alone, as the casts round it. Written in Float32 and copied, the Float32 y was held to the backward:
				 * the readers of the copy are ordered after its writer, and ggml's allocator counts that order as a read) */
				/* (its readers: the gradient, casts to BFloat16, and permutes or reshapes read only by such casts: the gradient's product's
				 * transposed operand) */
				std::function<bool(int32_t, int)> only = [&](int32_t k, int depth) {
					for (uint32_t q = 0; q < p->noutputs; q++) if (p->outputs[q] == k) return false;
					for (uint32_t j = (uint32_t)k + 1; j < p->nsteps; j++) {
						const sk_step &u = p->steps[j];
						for (uint32_t q = 0; q < u.noperands; q++) {
							if (u.operands[q] != k) continue;
							const bool ok = u.kind == SK_STEP_OP && ((u.op == SKOP_CAST && u.dtype == SK_BFLOAT16)
								|| (depth == 0 && u.op == SKOP_SOFTMAX_GRAD && q == 1 && u.operands[0] != k && attr_i(u, "of_output", 0))
								|| ((u.op == SKOP_PERMUTE_DIMS || u.op == SKOP_RESHAPE) && depth < 4 && only((int32_t)j, depth + 1)));
							if (!ok) return false;
						}
					}
					return true;
				};
				const bool only16 = rec && s.dtype == SK_FLOAT32 && only((int32_t)i, 0);
				if (only16) { op.io16 |= 4; pl->softmax_bf16_only++; }
				pl->vis_ops.push_back(op);
				pl->own_ops = true;
				const ggml_tensor *o = O(0).t;
				ggml_tensor *r = ggml_custom_4d(g, op.io16 & 4 ? GGML_TYPE_BF16 : GGML_TYPE_F32, o->ne[0], o->ne[1], o->ne[2], o->ne[3], args, na, own_op_cpu, 1, &pl->vis_ops.back());
				/* (the gradient reads the statistics the forward writes, a tensor of no operation: nothing made it run before the gradient, nor
				 * run at all where nothing else reads y (y (dy - sum(y dy)) of one element was not 0: the statistics were never written). It
				 * reads done, one value of y converted (a conversion: not a copy of a view), as a source that only orders (Plan::order_src):
				 * after the forward, y kept only until then. The forward itself as that source, or one tensor [y | statistics] whose view the
				 * gradient read, would hold y until the backward: the 1.96 GB of BFloat16 probabilities the recomputation saves at looks 12) */
				if (rec) pl->sm_fw[(int32_t)i] = { x, m, sc, stt, ggml_cast(g, ggml_view_1d(g, r, 1, 0), r->type == GGML_TYPE_F32 ? GGML_TYPE_F16 : GGML_TYPE_F32), op };
				v[i] = { r, s.dtype };
				pl->softmax_fused += (m ? 1 : 0) + (sc ? 1 : 0) + (x->type == GGML_TYPE_BF16 ? 1 : 0) > 0;
				return true;
			}
		}
#endif
		ggml_tensor *x = f32(cont(O(0).t)), *r;
		if (s.op == SKOP_SILU) r = ggml_silu(g, x);
		else if (s.op == SKOP_SOFTMAX) r = ggml_soft_max(g, x);
		else if (attr_i(s, "approximate", 0) && (cpu || own_tanh))   /* (and where ggml's tanh is an approximation, ternary round 4: ggml's gelu reads tanhf too) */
			   /* (ggml-cpu's tanh form reads a Float16 table: the decomposition's operations instead) */
			r = ggml_mul(g, ggml_scale(g, x, 0.5f), ggml_scale_bias(g, tanh_of(ggml_scale(g, ggml_add(g, x, ggml_mul(g, ggml_mul(g, ggml_scale(g, x, 0.044715f), x), x)), 0.7978845608028654f)), 1.0f, 1.0f));
		else r = attr_i(s, "approximate", 0) ? ggml_gelu(g, x) : ggml_gelu_erf(g, x);
		v[i] = { as_dt(r, s.dtype), s.dtype };
		return true;
	}
	case SKOP_RMS_NORM_GRAD: {   /* dy, x, w: dx = RMS_NORM_BACK(dy w', x), dw = the sum over the rows of dy rms_norm(x) (w' = w, or 1 + w) */
		float eps = (float)attr_f(s, "eps", 1e-6);
#ifdef SKEIN_GGML_CUDA_KERNELS
		{   /* (compiler 4) dx not read (a generated kernel computes it, the operation kept for dw): dw alone by the plugin's kernel (VIS_RMS_DW),
			 * dy and x read as they are (Float32 or BFloat16), as torch's weight gradient reads them */
			bool dx_read = false;
			for (uint32_t j = i + 1; j < p->nsteps && !dx_read; j++) {
				const sk_step &u = p->steps[j];
				dx_read = u.kind == SK_STEP_OP && u.op == SKOP_RESULT && u.noperands == 1 && u.operands[0] == (int32_t)i && u.niv > 0 && u.iv[0] == 0;
			}
			ggml_tensor *dy0 = cont(O(0).t), *x0 = cont(O(1).t);
			auto ok16 = [](const ggml_tensor *t) { return t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_BF16; };
			int64_t nw[4];
			if (cuda && pl->vis_norm && !dx_read && ok16(dy0) && ok16(x0) && ggml_are_same_shape(dy0, x0) && ne_of(st(2), nw)) {
				const int64_t D = x0->ne[0], R = ggml_nelements(x0) / D;
				VisOp op;
				op.kind = VIS_RMS_DW; op.N = R; op.D = D; op.eps = eps;
				op.io16 = (dy0->type == GGML_TYPE_BF16 ? 1 : 0) | (x0->type == GGML_TYPE_BF16 ? 2 : 0);
				pl->vis_ops.push_back(op);
				pl->own_ops = true;
				ggml_tensor *args[2] = { dy0, x0 };
				ggml_tensor *r = ggml_custom_4d(g, GGML_TYPE_F32, 2 * D, 1, 1, 1, args, 2, own_op_cpu, 1, &pl->vis_ops.back());   /* [dw | D unused] */
				const int dwt = p->steps[s.operands[2]].dtype;
				res[i] = { { nullptr, p->steps[s.operands[1]].dtype }, { as_dt(ggml_reshape_4d(g, ggml_view_1d(g, r, D, 0), nw[0], nw[1], nw[2], nw[3]), dwt), dwt } };
				return true;
			}
		}
#endif
		ggml_tensor *dy = f32(cont(O(0).t)), *x = f32(cont(O(1).t)), *w_ = f32(cont(O(2).t));
		if (attr_i(s, "offset", 0)) w_ = ggml_scale_bias(g, w_, 1.0f, 1.0f);
		int64_t D = x->ne[0], R = ggml_nelements(x) / D;
		ggml_tensor *dz = ggml_mul(g, dy, ggml_reshape_1d(g, w_, D)), *dx = runs(ggml_rms_norm_back(g, dz, x, eps));
		if (!dx) {   /* (ggml-metal has no RMS_NORM_BACK) its formula: (dz - n mean(n dz)) / rms, n = rms_norm(x), rms = sqrt(mean(x^2) + eps) per row */
			ggml_tensor *n = ggml_rms_norm(g, x, eps), *rms = ggml_sqrt(g, ggml_scale_bias(g, ggml_mean(g, ggml_sqr(g, x)), 1.0f, eps));
			dx = ggml_div(g, ggml_sub(g, dz, ggml_mul(g, n, ggml_mean(g, ggml_mul(g, n, dz)))), rms);
		}
		ggml_tensor *pr = ggml_reshape_2d(g, ggml_mul(g, dy, ggml_rms_norm(g, x, eps)), D, R);
		ggml_tensor *dw = ggml_reshape_1d(g, ggml_sum_rows(g, copy(ggml_transpose(g, pr))), D);
		int64_t nw[4];
		if (!ne_of(st(2), nw)) return false;
		const int dxt = p->steps[s.operands[1]].dtype, dwt = p->steps[s.operands[2]].dtype;   /* (narrow operands: the results rounded once to their dtypes) */
		res[i] = { { as_dt(dx, dxt), dxt }, { as_dt(ggml_reshape_4d(g, dw, nw[0], nw[1], nw[2], nw[3]), dwt), dwt } };
		return true;
	}
	case SKOP_SOFTMAX_GRAD: {   /* dy, x: SOFT_MAX_BACK(dy, softmax(x)); of_output: dy, y (grad()'s: the forward's result, not softmax again) */
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* (compiler 4) from y on ggml-cuda: the plugin's kernel (vis_softmax_grad), y and dy read as they are, dx in the step's dtype */
		if (cuda && attr_i(s, "of_output", 0) && (s.dtype == SK_FLOAT32 || s.dtype == SK_BFLOAT16)) {
			ggml_tensor *dy = cont(O(0).t), *y = cont(O(1).t);
			/* dy: the BFloat16 value a widening read, as it is */
			if (dy->type == GGML_TYPE_F32 && own_op(dy) && dy->src[0] && dy->src[0]->type == GGML_TYPE_BF16 && ggml_is_contiguous(dy->src[0]) && ggml_are_same_shape(dy->src[0], dy))
				for (const VisOp &cv : pl->vis_ops) if ((const void *)&cv == custom_params(dy).userdata) { if (cv.kind == VIS_TO_F32) dy = dy->src[0]; break; }
			if ((dy->type == GGML_TYPE_F32 || dy->type == GGML_TYPE_BF16) && (y->type == GGML_TYPE_F32 || y->type == GGML_TYPE_BF16) && ggml_are_same_shape(dy, y)) {
				VisOp op;
				op.kind = VIS_SOFTMAX_GRAD; op.C = y->ne[0]; op.N = ggml_nelements(y) / op.C;
				ggml_tensor *args[6] = { dy, y, nullptr, nullptr, nullptr, nullptr };
				int na = 2, done_at = -1;
				auto fw = pl->sm_fw.find(s.operands[1]);
				if (fw != pl->sm_fw.end() && fw->second.op.N == op.N && fw->second.op.C == op.C && (int64_t)ggml_nelements(fw->second.x) == ggml_nelements(y)) {
					/* (y recomputed: srcs dy, x, the mask, the scale, the statistics; the forward's layout) */
					const Plan::SmFw &f = fw->second;
					op = f.op; op.kind = VIS_SOFTMAX_GRAD; op.y16_src = 0; op.y16_only = false;
					op.sm_rec = true;
					args[1] = f.x;
					if (f.m) { op.sm_m = na; args[na++] = f.m; }
					if (f.sc) { op.sm_s = na; args[na++] = f.sc; }
					op.sm_st = na; args[na++] = f.st;
					done_at = na; args[na++] = f.done;
					op.io16 = (f.x->type == GGML_TYPE_BF16 ? 1 : 0);
					pl->softmax_recomputed++;
				} else op.io16 = y->type == GGML_TYPE_BF16 ? 1 : 0;
				op.io16 |= (dy->type == GGML_TYPE_BF16 ? 2 : 0) | (s.dtype == SK_BFLOAT16 ? 4 : 0);
				pl->vis_ops.push_back(op);
				pl->own_ops = true;
				v[i] = { ggml_custom_4d(g, s.dtype == SK_BFLOAT16 ? GGML_TYPE_BF16 : GGML_TYPE_F32, y->ne[0], y->ne[1], y->ne[2], y->ne[3], args, na, own_op_cpu, 1, &pl->vis_ops.back()), s.dtype };
				if (done_at >= 0) pl->order_src[v[i].t] |= 1u << done_at;   /* (done orders the gradient after the forward: no operand) */
				return true;
			}
		}
#endif
		ggml_tensor *dy = f32(cont(O(0).t)), *x = f32(cont(O(1).t));
		ggml_tensor *y = attr_i(s, "of_output", 0) ? x : ggml_soft_max(g, x), *r = runs(ggml_soft_max_ext_back(g, dy, y, 1.0f, 0.0f));
		if (!r) r = ggml_mul(g, y, ggml_sub(g, dy, ggml_sum_rows(g, ggml_mul(g, y, dy))));   /* (ggml-metal has no SOFT_MAX_BACK) y (dy - sum(y dy)) per row */
		v[i] = { as_dt(r, s.dtype), s.dtype };
		return true;
	}
	case SKOP_ATTENTION_GRAD: {   /* (widen round 5) q [B, Hq, T, D], k [B, Hk, S, D], v [B, Hk, S, Dv], dy [B, Hq, T, Dv]: the probabilities P again (the
	                               * scores' product and ggml's softmax with the causal mask, Float32), dP = dy v^T, dS = SOFT_MAX_BACK(dP, P) (with the
	                               * scale), dq = dS k, dk = dS^T q, dv = P^T dy; a key head's dk and dv the sum over its query heads. The decomposition
	                               * was dozens of element-wise passes over [B, H, T, S] per layer: SmolLM2-135M at 4096 tokens a step spent about
	                               * half its 1.4 s there */
		const sk_step &qs = st(0), &ks = st(1), &vs = st(2);
		const int64_t B = qs.dims[0], Hq = qs.dims[1], T = qs.dims[2], D = qs.dims[3], Hk = ks.dims[1], S = ks.dims[2], Dv = vs.dims[3], G = Hq / Hk;
		const float scale = (float)attr_f(s, "scale", 1.0 / std::sqrt((double)D));
		ggml_tensor *q = nullptr, *k = nullptr, *vv = nullptr, *dy = nullptr, *vinv = nullptr;   /* ggml: [D, T, Hq, B] ... (compiler 4: the Float32 copies
		                                                                                 * made where they are read, the decomposition's; the kernel reads
		                                                                                 * BFloat16 q, k, v and dy as they are) */
		int64_t vlay[3];
		const bool v_view = cuda && pl->vis_attn_grad && getenv("SKEIN_GGML_NO_ATTN_GRAD_VIEWS") == nullptr && attn_view(O(2).t, vlay);
#ifdef SKEIN_GGML_CUDA_KERNELS
		const bool vis_path = cuda && pl->vis_attn_grad && s.noperands == 4 && D == Dv && skein_vision_attention_grad_has(D) && Hq * T * D <= INT32_MAX && Hk * S * D <= INT32_MAX;
#else
		const bool vis_path = false;
#endif
		if (vis_path) vv = v_view ? attn_view(O(2).t, vlay) : O(2).t->type == GGML_TYPE_BF16 ? O(2).t : f32(cont(O(2).t));   /* (compiler 4: the kernel scales v itself, VisOp::v_scale) */
		else {
			q = f32(cont(O(0).t)); k = f32(cont(O(1).t)); dy = f32(cont(O(3).t));
			vv = attention_v_scaled(v_view ? attn_view(O(2).t, vlay) : f32(cont(O(2).t)), sk_step_precision(p, &s), &vinv);   /* (dq and dk are scaled back below) */
		}
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* (widen round 7) the plugin's fused backward (vision.cu: FlashAttention-2's, the probabilities never in memory), causal or no mask; the
		 * decomposition below is its reference (option attention_grad_kernel=off) and what runs elsewhere */
		if (vis_path) {
			VisOp op;
			op.kind = VIS_ATTENTION_GRAD; op.B = B; op.Hq = Hq; op.Hk = Hk; op.T = T; op.Sk = S; op.D = D; op.attn_scale = scale; op.causal = attr_i(s, "causal", 0) != 0;
			/* (compiler 4, decision) at 'medium' and below (autocast's BFloat16 activations) BFloat16 as FlashAttention's, no scales; Float16 values keep the
			 * Float16 kernels with their powers of two */
			op.attn_bf16 = sk_step_precision(p, &s) <= SK_PRECISION_MEDIUM && qs.dtype != SK_FLOAT16 && !low16;   /* (low16: the model's lower dtype is Float16, libskein's sk_program_low_dtype(): the Float16 kernels) */
			op.v_scale = !op.attn_bf16 && sk_step_precision(p, &s) < SK_PRECISION_HIGHEST;
			if (!check) (op.attn_bf16 ? pl->attn_bf16 : pl->attn_scaled)++;
			/* (widen round 14) an operand that is the permute of [B, rows, heads, D] to heads first (a model's split into heads, and the gradient
			 * of its join) read where it is; with q, k and v so, the gradients written as [B, rows, heads, D] and given as the permute of that (the
			 * model's permute back is then a view): 19 copies a layer of SmolLM2's step, 19 of its 225 ms. SKEIN_GGML_NO_ATTN_GRAD_VIEWS=1: copies */
			const bool no_views = getenv("SKEIN_GGML_NO_ATTN_GRAD_VIEWS") != nullptr;
			/* (compiler 4) each operand as any view of it (attn_view): a slice of a fused qkv product split into heads, the scaled v, the
			 * gradient of the model's join of the heads; the gradients written [B, rows, heads, D] where q lies so, given as the permute */
			ggml_tensor *in[4] = { O(0).t, O(1).t, vis_path && O(2).t->type == GGML_TYPE_BF16 ? O(2).t : vv, O(3).t }, *args[4];
			/* (compiler 4, autocast) BFloat16 operands (q, k and v stored so) read as they are by the BFloat16 kernels, all four in BFloat16 */
			bool in16 = false;
			for (int j = 0; j < 4; j++) in16 = in16 || in[j]->type == GGML_TYPE_BF16;
			in16 = in16 && op.attn_bf16;
			if (in16) { op.io16 |= 1; for (int j = 0; j < 4; j++) in[j] = bf16_of(in[j]); }
			/* (dq, dk and dv of BFloat16 q, k and v: BFloat16 values, as torch's, whatever lays them out: the view of the packed ones and a concat
			 * of copies gave other bits, tests/ggml/attention_qkv_slices.phpt) */
			if (op.attn_bf16 && qs.dtype == SK_BFLOAT16 && ks.dtype == SK_BFLOAT16 && vs.dtype == SK_BFLOAT16) op.io16 |= 8;
			const ggml_type at = in16 ? GGML_TYPE_BF16 : GGML_TYPE_F32;
			const size_t es = ggml_type_size(at);
			for (int j = 0; j < 4; j++) {
				args[j] = no_views ? nullptr : attn_view(in[j], op.lay[j], at);
				if (!args[j]) { op.lay[j][0] = 0; args[j] = in16 ? cont(in[j]) : f32(cont(in[j])); }
			}
			op.out_rows_first = op.lay[0][0] && op.lay[0][1] < op.lay[0][2];
			/* (compiler 4) q, k and v the slices of one fused qkv product's rows ([B, rows, (Hq + 2 Hk) D], split into heads): dq, dk and dv written
			 * the same way, the slices of one [B, rows, (Hq + 2 Hk) D] value, so that the model's concat of them (the product's gradient) is that
			 * value (the concat of adjacent views below), where it padded dq and set dk and dv into it: 2 ms of the chess step */
			const int64_t W = (Hq + 2 * Hk) * D;
			op.out_packed = !vinv && T == S && op.out_rows_first && op.lay[1][0] && op.lay[2][0] && args[0]->view_src && args[1]->view_src == args[0]->view_src
				&& args[2]->view_src == args[0]->view_src && op.lay[0][2] == W && op.lay[1][2] == W && op.lay[2][2] == W && op.lay[0][1] == D && op.lay[1][1] == D
				&& op.lay[2][1] == D && op.lay[0][0] == T * W && op.lay[1][0] == T * W && op.lay[2][0] == T * W
				&& args[1]->view_offs == args[0]->view_offs + (size_t)(Hq * D) * es && args[2]->view_offs == args[0]->view_offs + (size_t)((Hq + Hk) * D) * es;
			/* (compiler 4, autocast) those BFloat16 values stored as BFloat16 (io16 16), as torch's flash backward stores them (its sums in Float32
			 * in the kernel): no conversion for the products that read them, half the bytes written, and the qkv product's bias summed as
			 * BFloat16. Held in Float32, the chess step converted each layer's [32768, 1536] gradient twice. Not with v's scale (vinv: dq and dk
			 * multiplied back after, in Float32) */
			const bool o16 = (op.io16 & 8) && !vinv;
			if (o16) op.io16 |= 16;
			pl->attn_grad_bf16 += o16 ? 1 : 0;
			pl->vis_ops.push_back(op);
			pl->own_ops = true;
			const int64_t nq = B * Hq * T * D, nk = B * Hk * S * D, nall = nq + 2 * nk + 2 * B * Hq * T + 2 * B * Hk * 64;
			/* (compiler 4) the forward of the same q, k and v in this plan kept its o and lse (attn_lse): read, as FlashAttention-2's backward */
			ggml_tensor *args6[6] = { args[0], args[1], args[2], args[3], nullptr, nullptr };
			int nargs = 4;
			if (op.attn_bf16 && !vinv)
				for (int32_t j = (int32_t)i - 1; j >= 0; j--) {
					const sk_step &u = p->steps[j];
					if (u.kind != SK_STEP_OP || u.op != SKOP_ATTENTION || u.noperands != 3 || !attn_same_qkv(p, s, u)) continue;
					auto it = pl->attn_fw.find(j);
					if (it == pl->attn_fw.end()) break;
					/* o: its BFloat16 copy where the plan casts it (autocast's, for the output projection: the value saved for that product's
					 * gradient, as torch saves attention's BFloat16 result), else o; the Float32 o is then not held until the backward */
					ggml_tensor *o = it->second.o;
					for (int32_t u = j + 1; u < (int32_t)i && o->type != GGML_TYPE_BF16; u++) {   /* (a cast of o, or of its permute or reshape: the conversion of o's bytes) */
						const sk_step &cs = p->steps[u];
						if (cs.kind != SK_STEP_OP || cs.op != SKOP_CAST || cs.dtype != SK_BFLOAT16 || !v[u].t) continue;
						int32_t src = cs.operands[0];
						while (src > j && p->steps[src].kind == SK_STEP_OP && (p->steps[src].op == SKOP_PERMUTE_DIMS || p->steps[src].op == SKOP_RESHAPE)) src = p->steps[src].operands[0];
						if (src != j) continue;
						ggml_tensor *c = v[u].t;
						while (c && (c->op == GGML_OP_PERMUTE || c->op == GGML_OP_RESHAPE || c->op == GGML_OP_TRANSPOSE || (c->op == GGML_OP_VIEW && c->view_offs == 0)) && c->src[0]) c = c->src[0];
						if (c && c->type == GGML_TYPE_BF16 && ggml_is_contiguous(c) && ggml_nelements(c) == ggml_nelements(o) && c->src[0] == o) o = c;
					}
					args6[4] = o; args6[5] = it->second.lse; nargs = 6;
					pl->vis_ops.back().ag_fw = true; pl->vis_ops.back().ag_o16 = o->type == GGML_TYPE_BF16; pl->vis_ops.back().ag_o_rows = it->second.rows_first;
					pl->attn_fw_used++;
					break;
				}
			/* (BFloat16 results: the same bytes as BFloat16 elements, lse, Dr and the pieces at their Float32 offsets) */
			ggml_tensor *r = ggml_custom_4d(g, o16 ? GGML_TYPE_BF16 : GGML_TYPE_F32, o16 ? 2 * nall : nall, 1, 1, 1, args6, nargs, own_op_cpu, 1, &pl->vis_ops.back());   /* [dq | dk | dv | lse, Dr | pass 0's 64 pieces of |dy|'s largest a key head (vision.cu, AG_SPLIT)] */
			const size_t f = o16 ? 2 : sizeof(float);
			const int rdt = o16 ? SK_BFLOAT16 : SK_FLOAT32;
			auto back = [&](ggml_tensor *t) { return vinv ? ggml_mul(g, t, vinv) : t; };   /* (archs round 14: dq and dk are linear in the scaled v) */
			if (op.out_packed)
				res[i] = { { ggml_permute(g, ggml_view_4d(g, r, D, Hq, T, B, D * f, W * f, T * W * f, 0), 0, 2, 1, 3), rdt },
				           { ggml_permute(g, ggml_view_4d(g, r, D, Hk, S, B, D * f, W * f, S * W * f, Hq * D * f), 0, 2, 1, 3), rdt },
				           { ggml_view_4d(g, r, D, S, Hk, B, W * f, D * f, S * W * f, (Hq + Hk) * D * f), rdt } };
			else if (op.out_rows_first)   /* (dq and dk scaled back where they lie, [D, heads, rows, B], then the permute: no copy) */
				res[i] = { { ggml_permute(g, back(ggml_view_4d(g, r, D, Hq, T, B, D * f, Hq * D * f, T * Hq * D * f, 0)), 0, 2, 1, 3), rdt },
				           { ggml_permute(g, back(ggml_view_4d(g, r, D, Hk, S, B, D * f, Hk * D * f, S * Hk * D * f, nq * f)), 0, 2, 1, 3), rdt },
				           { ggml_view_4d(g, r, D, S, Hk, B, Hk * D * f, D * f, S * Hk * D * f, (nq + nk) * f), rdt } };
			else
				res[i] = { { back(ggml_view_4d(g, r, D, T, Hq, B, D * f, T * D * f, Hq * T * D * f, 0)), rdt },
				           { back(ggml_view_4d(g, r, D, S, Hk, B, D * f, S * D * f, Hk * S * D * f, nq * f)), rdt },
				           { ggml_view_4d(g, r, D, S, Hk, B, D * f, S * D * f, Hk * S * D * f, (nq + nk) * f), rdt } };
			return true;
		}
#endif
		if (!ggml_is_contiguous(vv)) vv = cont(vv);   /* (a view of v, attn_view(): the decomposition's products want it contiguous) */
		ggml_tensor *mask = nullptr;
		if (attr_i(s, "causal", 0)) {
			for (Aux &x : pl->aux) if (x.kind == AUX_CAUSAL && x.T == T && x.MAX == S) mask = x.t;
			if (!mask) {
				mask = fa_leaf(S, T, T);   /* (the leaf attention's flash attention may share: its room) */
				Aux a; a.kind = AUX_CAUSAL; a.pos_step = -1; a.t = mask; a.T = T; a.MAX = S;
				pl->aux.push_back(a);
			}
			mask = fa_rows(mask, T, 1);
		}
		ggml_tensor *P = ggml_soft_max_ext(g, ggml_mul_mat(g, k, q), mask, scale, 0.0f);   /* [S, T, Hq, B] */
		ggml_tensor *dP = ggml_mul_mat(g, vv, dy);   /* [S, T, Hq, B] */
		ggml_tensor *dS = runs(ggml_soft_max_ext_back(g, dP, P, scale, 0.0f));
		if (!dS) dS = ggml_scale(g, ggml_mul(g, P, ggml_sub(g, dP, ggml_sum_rows(g, ggml_mul(g, P, dP)))), scale);   /* (no SOFT_MAX_BACK: ggml-metal) */
		ggml_tensor *dq = ggml_mul_mat(g, copy(ggml_transpose(g, k)), dS);   /* [D, T, Hq, B] */
		ggml_tensor *dk = ggml_mul_mat(g, copy(ggml_transpose(g, q)), copy(ggml_transpose(g, dS)));   /* [D, S, Hq, B] */
		ggml_tensor *dv = ggml_mul_mat(g, copy(ggml_transpose(g, dy)), copy(ggml_transpose(g, P)));   /* [Dv, S, Hq, B] */
		auto heads = [&](ggml_tensor *x, int64_t n0) {   /* [n0, S, Hq, B] -> [n0, S, Hk, B]: the sum over each key head's G query heads (h = hk G + j) */
			if (G == 1) return x;
			ggml_tensor *r = ggml_reshape_3d(g, x, n0 * S, G, Hk * B);
			r = ggml_sum_rows(g, copy(ggml_permute(g, r, 1, 0, 2, 3)));   /* [1, n0 S, Hk B] */
			return ggml_reshape_4d(g, r, n0, S, Hk, B);
		};
		if (vinv) { dq = ggml_mul(g, dq, vinv); dk = ggml_mul(g, dk, vinv); }
		res[i] = { { dq, SK_FLOAT32 }, { heads(dk, D), SK_FLOAT32 }, { heads(dv, Dv), SK_FLOAT32 } };
		return true;
	}
	case SKOP_LAYER_NORM_GRAD: {   /* (widen round 13) dy, x, weight, bias: dx = rstd (g - mean(g) - xh mean(g xh)), g = dy w, xh = (x - mean) rstd; dweight = the sum
	                               * over the rows of dy xh, dbias of dy. The gradient of the decomposition was about ten passes over [rows, D] (ViT-B/16's step) */
		const sk_step &xs = st(1);
		const int64_t D = xs.dims[xs.ndim - 1];
		int64_t rows = 1;
		for (int a = 0; a + 1 < xs.ndim; a++) rows *= xs.dims[a];
		const float eps = (float)attr_f(s, "eps", 1e-5);
		const int dxt = xs.dtype, dwt = st(2).dtype, dbt = st(3).dtype;
		int64_t xne[4];
		ne_of(xs, xne);
		ggml_tensor *dy = ggml_reshape_2d(g, f32(cont(O(0).t)), D, rows), *x = ggml_reshape_2d(g, f32(cont(O(1).t)), D, rows), *w = f32(cont(O(2).t));
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (cuda && pl->vis_norm) {
			VisOp op;
			op.kind = VIS_LAYER_NORM_GRAD; op.N = rows; op.D = D; op.eps = eps;
			/* (compiler 4) its dx is this kernel's (with the residual add as its epilogue: epilogue_add()): the result's step is the plugin's own,
			 * no generated kernel takes it. A generated kernel took dx with its widenings, the kernel here ran for dw and db anyway, and the add
			 * ran apart: the chess step 150.5 -> 155 ms */
			for (uint32_t j = i + 1; j < p->nsteps; j++) {
				const sk_step &u = p->steps[j];
				if (u.kind == SK_STEP_OP && u.op == SKOP_RESULT && u.noperands == 1 && u.operands[0] == (int32_t)i && u.niv > 0 && u.iv[0] == 0) own_step((int32_t)j);
			}
			pl->vis_ops.push_back(op);
			pl->own_ops = true;
			ggml_tensor *args[3] = { dy, x, w };
			ggml_tensor *r = ggml_custom_4d(g, GGML_TYPE_F32, rows * D + 2 * D, 1, 1, 1, args, 3, own_op_cpu, 1, &pl->vis_ops.back());   /* [dx | dw | db] */
			const size_t f = sizeof(float);
			res[i] = { { as_dt(shaped(ggml_view_1d(g, r, rows * D, 0), xne), dxt), dxt }, { as_dt(ggml_view_1d(g, r, D, rows * D * f), dwt), dwt },
			           { as_dt(ggml_view_1d(g, r, D, (rows * D + D) * f), dbt), dbt } };
			return true;
		}
#endif
		ggml_tensor *cen = ggml_sub(g, x, ggml_scale(g, ggml_sum_rows(g, x), 1.0f / (float)D));
		ggml_tensor *sd = ggml_sqrt(g, ggml_scale_bias(g, ggml_scale(g, ggml_sum_rows(g, ggml_sqr(g, cen)), 1.0f / (float)D), 1.0f, eps));   /* [1, rows] */
		ggml_tensor *xh = ggml_div(g, cen, sd), *gw = ggml_mul(g, dy, w);
		ggml_tensor *a = ggml_scale(g, ggml_sum_rows(g, gw), 1.0f / (float)D), *b = ggml_scale(g, ggml_sum_rows(g, ggml_mul(g, gw, xh)), 1.0f / (float)D);
		ggml_tensor *dx = ggml_div(g, ggml_sub(g, ggml_sub(g, gw, a), ggml_mul(g, xh, b)), sd);
		auto col_sum = [&](ggml_tensor *t) { return ggml_reshape_1d(g, ggml_sum_rows(g, ggml_cont(g, ggml_transpose(g, t))), D); };   /* [D, rows] -> [D] */
		res[i] = { { as_dt(shaped(dx, xne), dxt), dxt }, { as_dt(col_sum(ggml_mul(g, dy, xh)), dwt), dwt }, { as_dt(col_sum(dy), dbt), dbt } };
		return true;
	}
	case SKOP_GELU_GRAD: {   /* (widen round 13) dy, x: dy gelu'(x) (erf: Phi(x) + x phi(x); tanh form: its derivative) */
		const bool tf = attr_i(s, "approximate", 0) != 0;
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (cuda) {   /* (compiler 4, autocast) BFloat16 operands and result read and written as they are (io16), Float32 inside */
			VisOp op;
			auto as_is = [&](ggml_tensor *t, int bit) { if (t->type == GGML_TYPE_BF16) { ggml_tensor *c = cont(t); op.io16 |= bit; return c; } return f32(cont(t)); };
			ggml_tensor *dy = as_is(O(0).t, 1), *x = as_is(O(1).t, 2);
			const bool o16 = s.dtype == SK_BFLOAT16;
			if (o16) op.io16 |= 4;
			op.kind = VIS_GELU_GRAD; op.N = ggml_nelements(x); op.tanh_form = tf;
			pl->vis_ops.push_back(op);
			pl->own_ops = true;
			/* in dy's memory where gelu_grad is dy's last reader (a value of the graph, read by nothing else, through same-dtype casts and reshapes
			 * of one reader each) and the result has dy's dtype: PyTorch's GeluBackward writes a new tensor too, but ggml's allocator cannot reuse a
			 * custom operation's operand, and the two values of [tokens, 4 d] were the peak of a training step's backward pass (the chess encoder:
			 * 132 MiB a 512 boards) */
			int32_t q = s.operands[0];
			bool last = dy == O(0).t && dy->type == (o16 ? GGML_TYPE_BF16 : GGML_TYPE_F32) && ggml_is_contiguous(dy) && uses[q] == 1;
			while (last && p->steps[q].kind == SK_STEP_OP && (p->steps[q].op == SKOP_RESHAPE || (p->steps[q].op == SKOP_CAST && p->steps[p->steps[q].operands[0]].dtype == p->steps[q].dtype))) {
				q = p->steps[q].operands[0];
				last = uses[q] == 1;
			}
			const ggml_tensor *root = dy->view_src ? dy->view_src : dy;
			last = last && p->steps[q].kind == SK_STEP_OP && p->steps[q].op != SKOP_CONSTANT && !root->data && !root->buffer && !(root->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_PARAM));
			ggml_tensor *args[2] = { dy, x };
			ggml_tensor *r = last ? ggml_custom_inplace(g, dy, &x, 1, own_op_cpu, 1, &pl->vis_ops.back())
			                      : ggml_custom_4d(g, o16 ? GGML_TYPE_BF16 : GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3], args, 2, own_op_cpu, 1, &pl->vis_ops.back());
			v[i] = { o16 ? r : as_dt(r, s.dtype), s.dtype };
			return true;
		}
#endif
		ggml_tensor *dy = f32(cont(O(0).t)), *x = f32(cont(O(1).t));
		int64_t ne[4] = { x->ne[0], x->ne[1], x->ne[2], x->ne[3] };
		ggml_tensor *d;
		if (tf) {
			ggml_tensor *x2 = ggml_mul(g, x, x);
			ggml_tensor *t = tanh_of(ggml_scale(g, ggml_add(g, x, ggml_mul(g, ggml_scale(g, x2, 0.044715f), x)), 0.7978845608028654f));
			ggml_tensor *dt = ggml_mul(g, ggml_scale_bias(g, x2, 3.0f * 0.044715f * 0.7978845608028654f, 0.7978845608028654f), ggml_scale_bias(g, ggml_mul(g, t, t), -0.5f, 0.5f));   /* 0.5 (1 - t^2) c (1 + 3 k x^2) */
			d = ggml_add(g, ggml_scale_bias(g, t, 0.5f, 0.5f), ggml_mul(g, x, dt));
		} else {
			ggml_tensor *pdf = ggml_scale(g, ggml_exp(g, ggml_scale(g, ggml_mul(g, x, x), -0.5f)), 0.3989422804014327f);
			d = ggml_add(g, ggml_scale_bias(g, erf_poly(ggml_scale(g, x, 0.7071067811865476f), ne), 0.5f, 0.5f), ggml_mul(g, x, pdf));
		}
		v[i] = { as_dt(ggml_mul(g, dy, d), s.dtype), s.dtype };
		return true;
	}
	case SKOP_SILU_GRAD:   /* dy, x: SILU_BACK */
		v[i] = { as_dt(ggml_silu_back(g, f32(cont(O(0).t)), f32(cont(O(1).t))), s.dtype), s.dtype };
		return true;
	case SKOP_ROPE_GRAD: {   /* dy, x, positions, freq_factors: ROPE_BACK of dy ([D, H, T] in ggml, as the forward ROPE), the same parameters */
		/* (widen round 14) on ggml-cuda dy's permute as a view where it is contiguous (dy the fused attention backward's gradient, written in the model's
		 * layout), and the result given as the permuted view (the model's permute back reads it as it is) */
		const bool rviews = cuda && !getenv("SKEIN_GGML_NO_ATTN_VIEWS");
		ggml_tensor *dy = rviews ? cont(ggml_permute(g, f32(O(0).t), 0, 2, 1, 3)) : copy(ggml_permute(g, f32(O(0).t), 0, 2, 1, 3));   /* [D, H, T, 1] */
		int64_t D = dy->ne[0], rd = attr_i(s, "rotary_dim", 0);
		ggml_tensor *pos = cont(O(2).t), *ff = s.noperands > 3 ? f32(cont(O(3).t)) : nullptr;
		if (pos->type != GGML_TYPE_I32) return no("rope_grad: positions of type %s", ggml_type_name(pos->type));
		bool il = attr_i(s, "interleaved", 0) != 0;
		ggml_tensor *r = ggml_rope_ext_back(g, dy, ggml_n_dims(pos) == 1 ? pos : ggml_reshape_1d(g, pos, ggml_nelements(pos)), ff, (int)(rd ? rd : D), il ? 0 : GGML_ROPE_TYPE_NEOX, 0,
			(float)attr_f(s, "theta", 10000.0), 1.0f, 0.0f, (float)attr_f(s, "attn_factor", 1.0), 0.0f, 0.0f);
		if (!runs(r)) return no("rope_grad: ggml's ROPE_BACK does not run these shapes here");
		v[i] = { as_dt(rviews ? ggml_permute(g, r, 0, 2, 1, 3) : copy(ggml_permute(g, r, 0, 2, 1, 3)), s.dtype), s.dtype };
		return true;
	}
	case SKOP_CROSS_ENTROPY: case SKOP_CROSS_ENTROPY_GRAD: {   /* the labels one-hot [V, N] (Float32: indices below 2^24, the claim checks it) */
		/* (widen round 7) the leading axes as rows; ignore_index: the row's labels all 0 (no loss, no gradient) and out of the mean's count.
		 * ggml's kernels give the mean over every row: times N for the sum, N / (the rows that count) for the mean with ignore_index */
		bool fwd = s.op == SKOP_CROSS_ENTROPY;
		ggml_tensor *lc = f32(cont(O(fwd ? 0 : 1).t)), *t = f32(cont(O(fwd ? 1 : 2).t));
		int64_t V = lc->ne[0], N = ggml_nelements(lc) / V;
		ggml_tensor *l = ggml_reshape_2d(g, lc, V, N);
		t = ggml_reshape_1d(g, t, N);
		const int64_t red = attr_i(s, "reduction", 0), ig = attr_i(s, "ignore_index", SK_NO_IGNORE_INDEX);
		ggml_tensor *keep = nullptr;   /* [1, N]: 1 where the target counts */
		if (ig != SK_NO_IGNORE_INDEX) {
			keep = ggml_reshape_2d(g, ggml_step(g, ggml_abs(g, ggml_scale_bias(g, t, 1.0f, -(float)ig))), 1, N);
			t = ggml_mul(g, t, ggml_reshape_1d(g, keep, N));   /* (an ignored target as class 0, its labels zeroed below) */
		}
		t = guard(t, 0.0, (double)(V - 1), "cross_entropy(): a target is not a class (0 .. " + std::to_string(V - 1) + ")");   /* (the decomposition: a NaN loss there) */
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* (widen round 7) on ggml-cuda the plugin's kernels (vision.cu): from the targets as they are, the logits read in their dtype; the
		 * one-hot labels below took five passes over the logits' size before ggml's two (option cross_entropy_kernel=off: those) */
		if (cuda && pl->vis_ce && N <= INT32_MAX) {
			ggml_tensor *tk = t;   /* (the target, -1 where it does not count) */
			if (keep) { ggml_tensor *k1 = ggml_reshape_1d(g, keep, N); tk = ggml_add(g, ggml_mul(g, t, k1), ggml_scale_bias(g, k1, 1.0f, -1.0f)); }
			ggml_tensor *raw = cont(O(fwd ? 0 : 1).t);
			ggml_tensor *L = raw->type == GGML_TYPE_BF16 || raw->type == GGML_TYPE_F32 ? ggml_reshape_2d(g, raw, V, N) : l;
			VisOp op;
			op.kind = fwd ? VIS_CROSS_ENTROPY : VIS_CROSS_ENTROPY_GRAD; op.N = N; op.ce_V = V; op.ce_sum = red == 1;
			pl->vis_ops.push_back(op);
			pl->own_ops = true;
			if (fwd) {
				ggml_tensor *args[2] = { L, tk };
				ggml_tensor *r = ggml_custom_4d(g, GGML_TYPE_F32, N + 1, 1, 1, 1, args, 2, own_op_cpu, 1, &pl->vis_ops.back());   /* [the rows' losses | the result] */
				v[i] = { as_dt(ggml_view_1d(g, r, 1, (size_t)N * sizeof(float)), s.dtype), s.dtype };
			} else {
				ggml_tensor *args[3] = { ggml_reshape_1d(g, f32(cont(O(0).t)), 1), L, tk };
				ggml_tensor *r = ggml_custom_4d(g, GGML_TYPE_F32, N * V + 1, 1, 1, 1, args, 3, own_op_cpu, 1, &pl->vis_ops.back());   /* [the gradient | its scale] */
				v[i] = { as_dt(ggml_reshape(g, ggml_view_1d(g, r, N * V, 0), lc), s.dtype), s.dtype };
			}
			return true;
		}
#endif
		ggml_tensor *iota = rep(ggml_arange(g, 0.0f, (float)V, 1.0f), l);
		ggml_tensor *tt = rep(ggml_reshape_2d(g, t, 1, N), l);
		ggml_tensor *lab = ggml_scale_bias(g, ggml_step(g, ggml_abs(g, ggml_sub(g, iota, tt))), -1.0f, 1.0f);
		if (keep) lab = ggml_mul(g, lab, keep);
		int64_t one[4] = { 1, 1, 1, 1 };
		ggml_tensor *factor = nullptr;   /* [1]: what turns ggml's mean over every row into the result */
		if (red == 1) factor = ggml_reshape_1d(g, filled(one, (float)N), 1);
		else if (keep) factor = ggml_div(g, ggml_reshape_1d(g, filled(one, (float)N), 1), ggml_reshape_1d(g, ggml_sum(g, keep), 1));
		if (fwd) {
			ggml_tensor *r = runs(ggml_cross_entropy_loss(g, l, lab));
			if (!r) {   /* mean(logsumexp(l) - l[target]) with ggml's operations: the row maximum by argmax */
				ggml_tensor *am = argmax0(g, l);
				ggml_tensor *mx = ggml_reshape_2d(g, get_rows(g, ggml_reshape_3d(g, l, 1, V, N), ggml_reshape_2d(g, am, 1, N)), 1, N);
				ggml_tensor *lse = ggml_add(g, ggml_log(g, ggml_sum_rows(g, ggml_exp(g, ggml_sub(g, l, rep(mx, l))))), mx);
				ggml_tensor *pick = ggml_sum_rows(g, ggml_mul(g, l, lab));
				ggml_tensor *row = ggml_sub(g, lse, pick);
				if (keep) row = ggml_mul(g, row, keep);
				r = ggml_scale(g, ggml_sum(g, row), 1.0f / (float)N);
			}
			r = ggml_reshape_1d(g, r, 1);
			if (factor) r = ggml_mul(g, r, factor);
			v[i] = { as_dt(r, s.dtype), s.dtype };
		} else {
			ggml_tensor *dy = ggml_reshape_1d(g, f32(cont(O(0).t)), 1);
			if (factor) dy = ggml_mul(g, dy, factor);
			ggml_tensor *r = runs(ggml_cross_entropy_loss_back(g, dy, l, lab)   /* (ggml.c: a the gradient, b the logits, c the labels; ggml.h names them otherwise) */);
			if (!r) r = ggml_scale(g, ggml_mul(g, ggml_sub(g, ggml_soft_max(g, l), lab), rep(dy, l)), 1.0f / (float)N);   /* (softmax - one-hot) dy / N */
			if (keep) r = ggml_mul(g, r, keep);   /* (an ignored row: softmax - 0, no gradient) */
			v[i] = { as_dt(ggml_reshape(g, r, lc), s.dtype), s.dtype };
		}
		return true;
	}
	case SKOP_ADAMW: {   /* OPT_STEP_ADAMW on copies of p, m, v; its parameters [lr, b1, b2, eps, wd, 1 / (1 - b1^t), 1 / (1 - b2^t)] made here from the step t */
		double lr = attr_f(s, "lr", 1e-3), b1 = attr_f(s, "beta1", 0.9), b2 = attr_f(s, "beta2", 0.999), eps = attr_f(s, "eps", 1e-8), wd = attr_f(s, "weight_decay", 1e-2);
		/* (compiler 4) a gradient scaled by a scalar (g s: the clip's coefficient, every gradient's) and read by nothing else: the update of g by
		 * the plugin's own kernel, which scales it as it reads it (VIS_ADAMW), as torch's fused AdamW takes the clip's scale (grad_scale). The
		 * product was a node of its own over each gradient, written and read again */
		[[maybe_unused]] ggml_tensor *scale = nullptr;
		int32_t gst = s.operands[1];
		[[maybe_unused]] int32_t sc_step = -1;   /* (the scale's step: SKEIN_GGML_CUDA_KERNELS) */
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (cuda && !check && uses[gst] == 1) {
			const sk_step &ms = p->steps[gst];
			auto scalar = [&](int32_t k) {
				while (k >= 0 && p->steps[k].kind == SK_STEP_OP && (p->steps[k].op == SKOP_RESHAPE || p->steps[k].op == SKOP_BROADCAST_TO || p->steps[k].op == SKOP_CAST)) {
					if (p->steps[k].op == SKOP_CAST && !is_floatish(p->steps[k].dtype)) return -1;
					k = p->steps[k].operands[0];
				}
				return k >= 0 && p->steps[k].ndim == 0 && is_floatish(p->steps[k].dtype) ? k : -1;
			};
			if (ms.kind == SK_STEP_OP && ms.op == SKOP_MUL && ms.noperands == 2 && ms.dtype == SK_FLOAT32)
				for (int j = 0; j < 2 && !scale; j++) {
					const int32_t sc = scalar(ms.operands[j]), x = ms.operands[1 - j];
					if (sc < 0 || !v[sc].t || !v[x].t || p->steps[x].ndim != p->steps[s.operands[0]].ndim || ggml_nelements(v[x].t) != ggml_nelements(O(0).t)) continue;
					scale = ggml_reshape_1d(g, f32(cont(v[sc].t)), 1);
					gst = x; sc_step = sc;
					own_step(s.operands[1]);   /* (the product is the kernel's) */
				}
		}
#endif
		ggml_tensor *pc = ggml_cont(g, f32(O(0).t)), *gr = f32(cont(v[gst].t)), *mc = ggml_cont(g, f32(O(2).t)), *vc = ggml_cont(g, f32(O(3).t));
		ggml_tensor *t = ggml_reshape_1d(g, f32(cont(O(4).t)), 1);
		int64_t one[4] = { 1, 1, 1, 1 };
		auto c1 = [&](double x) { return ggml_reshape_1d(g, filled(one, (float)x), 1); };
		auto hat = [&](double b) { return ggml_div(g, c1(1.0), ggml_scale_bias(g, ggml_exp(g, ggml_scale(g, t, (float)std::log(b))), -1.0f, 1.0f)); };
		/* (widen round 12) made once for the updates of one step: a model's updates share t and the hyperparameters, and the vector is 14 small
		 * kernels (ResNet-50's step: 161 updates, about 2,250 of its 5,800 launches). SKEIN_GGML_NO_ADAMW_SHARE=1: one per update */
		const bool no_share = getenv("SKEIN_GGML_NO_ADAMW_SHARE") != nullptr;
		std::string key = expr_key(s.operands[4]);
		if (s.noperands > 5) for (uint32_t k = 5; k < s.noperands; k++) key += "|" + expr_key(s.operands[k]);
		else { char b[160]; snprintf(b, sizeof b, "|%a|%a|%a|%a|%a", lr, b1, b2, eps, wd); key += b; }
		ggml_tensor *&memo = adamw_prm[key];
		ggml_tensor *prm;
		if (memo && !no_share) prm = memo;
		else if (s.noperands > 5) {   /* the hyperparameters as values of the run */
			auto op = [&](uint32_t k) { return ggml_reshape_1d(g, f32(cont(O(k).t)), 1); };
			auto hatv = [&](ggml_tensor *b) { return ggml_div(g, c1(1.0), ggml_scale_bias(g, ggml_exp(g, ggml_mul(g, t, ggml_log(g, b))), -1.0f, 1.0f)); };
			ggml_tensor *B1 = op(6), *B2 = op(7);
			prm = op(5);
			for (ggml_tensor *x : { B1, B2, op(8), op(9), hatv(B1), hatv(B2) }) prm = ggml_concat(g, prm, x, 0);
		} else {
			prm = c1(lr);
			for (ggml_tensor *x : { c1(b1), c1(b2), c1(eps), c1(wd), hat(b1), hat(b2) }) prm = ggml_concat(g, prm, x, 0);
		}
		memo = prm;
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* (compiler 4) an update of an unscaled gradient too, of scale 1 (g 1 is g, and vis_adamw has ggml's operations in their order): every
		 * update of a step by the plugin's kernel, which runs them in launches of many (group_adamw()) */
		if (cuda && !check && !scale) scale = c1(1.0);
		if (scale) {
			ggml_tensor *&pr8 = adamw_prm[key + "|scale:" + (sc_step >= 0 ? expr_key(sc_step) : std::string("1"))];
			if (!pr8 || no_share) pr8 = ggml_concat(g, prm, scale, 0);
			VisOp op;
			op.kind = VIS_ADAMW; op.N = ggml_nelements(pc);
			if (sc_step >= 0) pl->adamw_scaled++;
			pl->vis_ops.push_back(op);
			pl->own_ops = true;
			/* (in place on p's copy, as ggml's AdamW: the copy is the input's memory for the run, set_state_pairs(). As a result of its own the
			 * new weights were copied into the parameters after every run: 153 copies, 162 MB, of the chess step with the clip) */
			ggml_tensor *args[4] = { gr, mc, vc, pr8 };
			ggml_tensor *r = ggml_custom_inplace(g, pc, args, 4, own_op_cpu, 1, &pl->vis_ops.back());
			if (gf) ggml_build_forward_expand(gf, r);   /* (it writes mc and vc where they are: it must run, whichever of them is read) */
			res[i] = { { r, SK_FLOAT32 }, { mc, SK_FLOAT32 }, { vc, SK_FLOAT32 } };
			return true;
		}
#endif
		pc->flags |= GGML_TENSOR_FLAG_PARAM;   /* (ggml_opt_step_adamw asks for it; ggml_set_param only takes leaves: pc is our copy) */
		ggml_tensor *r = ggml_opt_step_adamw(g, pc, gr, mc, vc, prm);
		if (gf) ggml_build_forward_expand(gf, r);   /* (the step updates pc, mc, vc where they are: it must run, whichever of them is read) */
		res[i] = { { r, SK_FLOAT32 }, { mc, SK_FLOAT32 }, { vc, SK_FLOAT32 } };
		return true;
	}
	case SKOP_ROPE: {   /* ggml's ROPE kernel, which computes the angles itself (theta_scale^i, sin and cos in Float32): within rope's contract.
	                     * rope(permute(X, [0, 2, 1, 3])) whose result only the inverse permutation reads: ROPE of X itself ([D, H, T] in ggml, as it wants) */
		const sk_step &ps = p->steps[s.operands[0]];
		auto swap12 = [](const sk_step &t) { return t.kind == SK_STEP_OP && t.op == SKOP_PERMUTE_DIMS && t.ndim == 4 && t.iv[0] == 0 && t.iv[1] == 2 && t.iv[2] == 1 && t.iv[3] == 3; };
		bool perm = swap12(ps) && uses[s.operands[0]] == 1;
		ggml_tensor *X = perm ? v[ps.operands[0]].t : nullptr;
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* (widen round 14) the permute read by others too (a training step's: its gradient reads it): the [B, T, H, D] it was copied from, not the copy
		 * permuted back and copied again (two copies of each q and k a layer) */
		if (!X && cuda && !getenv("SKEIN_GGML_NO_ATTN_VIEWS")) X = heads_split(O(0).t);
#endif
		if (!X) X = ggml_permute(g, O(0).t, 0, 2, 1, 3);   /* [D, H, T, 1] */
		X = f32(cont(X));
		int64_t D = X->ne[0], rd = attr_i(s, "rotary_dim", 0);
		ggml_tensor *pos = cont(O(1).t), *ff = s.noperands > 2 ? f32(cont(O(2).t)) : nullptr;
		{   /* positions written position + iota(T) (a position input of one element): a leaf filled when the plan runs, as llama.cpp's inp_pos (ggml's
		     * reordering pulls a rope forward to its norm only when its positions are a leaf) */
			auto thru = [&](int32_t k) { while (k >= 0 && p->steps[k].kind == SK_STEP_OP && p->steps[k].op == SKOP_RESHAPE) k = p->steps[k].operands[0]; return k; };
			int32_t a = thru(s.operands[1]);
			const sk_step &as = p->steps[a];
			if (as.kind == SK_STEP_OP && as.op == SKOP_ADD) {
				int32_t x0 = thru(as.operands[0]), x1 = thru(as.operands[1]);
				for (int sw = 0; sw < 2; sw++, std::swap(x0, x1)) {
					const sk_step &in_ = p->steps[x0], &ar = p->steps[x1];
					if (in_.kind != SK_STEP_INPUT || in_.ndim > 1 || (in_.ndim == 1 && in_.dims[0] != 1)) continue;
					if (ar.kind != SK_STEP_OP || ar.op != SKOP_ARANGE || ar.iv[0] != 0 || ar.iv[2] != 1 || ar.iv[3] || ar.iv[5]) continue;
					int64_t T = ggml_nelements(pos);
					ggml_tensor *leaf = nullptr;
					for (Aux &x : pl->aux) if (x.kind == AUX_POS32 && x.pos_step == x0 && x.T == T) leaf = x.t;
					if (!leaf) {
						leaf = ggml_new_tensor_1d(in, GGML_TYPE_I32, T);
						ggml_set_input(leaf);
						Aux ax; ax.kind = AUX_POS32; ax.pos_step = x0; ax.t = leaf; ax.T = T;
						pl->aux.push_back(ax);
					}
					pos = leaf;
					break;
				}
			}
		}
		if (pos->type != GGML_TYPE_I32) return no("rope: positions of type %s", ggml_type_name(pos->type));
		bool il = attr_i(s, "interleaved", 0) != 0;
		int64_t Bx = ggml_nelements(pos) == X->ne[2] ? 1 : X->ne[3];   /* (positions [T]: ggml's ROPE gives every sequence (ne[3]) the same positions) */
		if (Bx > 1) X = ggml_reshape_4d(g, X, X->ne[0], X->ne[1], X->ne[2] * Bx, 1);   /* (a batch with positions per row [B, 1, T]: the B * T tokens as one sequence of positions) */
		ggml_tensor *r = ggml_rope_ext(g, X, ggml_n_dims(pos) == 1 ? pos : ggml_reshape_1d(g, pos, ggml_nelements(pos)), ff, (int)(rd ? rd : D), il ? 0 : GGML_ROPE_TYPE_NEOX, 0,
			(float)attr_f(s, "theta", 10000.0), 1.0f, 0.0f, (float)attr_f(s, "attn_factor", 1.0), 0.0f, 0.0f);
		if (!runs(r)) return no("rope: ggml's ROPE does not run these shapes here");
		if (Bx > 1) r = ggml_reshape_4d(g, r, r->ne[0], r->ne[1], r->ne[2] / Bx, Bx);
		int dt = st(0).dtype;
		r = as_dt(r, dt);
		v[i] = { ggml_permute(g, r, 0, 2, 1, 3), dt };   /* (back to [D, T, H, 1]: a view; the inverse permutation that reads it is this memory) */
		return true;
	}
	case SKOP_ROPE_TABLES: {   /* x * cos + rot(x) * sin over the first rotary_dim features, in the dtype of the tables (Float32) */
		{   /* the whole feature axis: x cos + roll(x) s, s the sin table with rot's signs (the same products, a sign moved; one roll instead of copies and a
		     * concat). rope(permute(X, [0, 2, 1, 3])) whose result only the inverse permutation reads (the heads of a model): computed in X's layout,
		     * the tables broadcast over the heads, so neither permutation copies */
			int64_t rd0 = attr_i(s, "rotary_dim", 0);
			bool il = attr_i(s, "interleaved", 0) != 0;
			const sk_step &ps = p->steps[s.operands[0]];
			auto swap12 = [](const sk_step &t) { return t.kind == SK_STEP_OP && t.op == SKOP_PERMUTE_DIMS && t.ndim == 4 && t.iv[0] == 0 && t.iv[1] == 2 && t.iv[2] == 1 && t.iv[3] == 3; };
			bool perm = swap12(ps) && uses[s.operands[0]] == 1 && uses[i] == 1;
			if (perm) {
				bool back = false;
				for (uint32_t j = i + 1; j < p->nsteps && !back; j++) for (uint32_t k = 0; k < p->steps[j].noperands; k++) if (p->steps[j].operands[k] == (int32_t)i) back = swap12(p->steps[j]);
				perm = back;
			}
			ggml_tensor *X = f32(cont(perm ? v[ps.operands[0]].t : O(0).t)), *cs = f32(cont(O(1).t)), *sn = f32(cont(O(2).t));
			int64_t D = X->ne[0];
			bool tables = cs->ne[0] == D && sn->ne[0] == D && ggml_are_same_shape(cs, sn) && (!perm || (X->ne[3] == 1 && cs->ne[1] == X->ne[2] && cs->ne[2] == 1 && cs->ne[3] == 1));
			if ((rd0 == 0 || rd0 == D) && D % 2 == 0 && tables) {
				ggml_tensor *&ss = signed_sin[{ sn, il }];
				if (!ss) {
					if (il) {
						ggml_tensor *sp = ggml_reshape_4d(g, sn, 2, D / 2, sn->ne[1], sn->ne[2] * sn->ne[3]);
						auto col = [&](int c) { return ggml_cont(g, ggml_view_4d(g, sp, 1, sp->ne[1], sp->ne[2], sp->ne[3], sp->nb[1], sp->nb[2], sp->nb[3], (size_t)c * sp->nb[0])); };
						ss = ggml_reshape_4d(g, ggml_concat(g, ggml_neg(g, col(0)), col(1), 0), D, sn->ne[1], sn->ne[2], sn->ne[3]);
					} else {
						auto half = [&](int64_t from) { return ggml_cont(g, ggml_view_4d(g, sn, D / 2, sn->ne[1], sn->ne[2], sn->ne[3], sn->nb[1], sn->nb[2], sn->nb[3], (size_t)from * sn->nb[0])); };
						ss = ggml_concat(g, ggml_neg(g, half(0)), half(D / 2), 0);
					}
				}
				ggml_tensor *rolled = !ggml_nelements(X) ? nullptr   /* (no tokens: ggml_roll asserts a shift below each dimension, 0 < 0) */
					: il ? ggml_roll(g, ggml_reshape_4d(g, X, 2, D / 2, X->ne[1], X->ne[2] * X->ne[3]), 1, 0, 0, 0) : ggml_roll(g, X, (int)(D / 2), 0, 0, 0);
				if (rolled && runs(rolled)) {
					if (il) rolled = ggml_reshape_4d(g, rolled, D, X->ne[1], X->ne[2], X->ne[3]);
					ggml_tensor *c2 = perm ? ggml_reshape_4d(g, cs, D, 1, cs->ne[1], 1) : cs, *s2 = perm ? ggml_reshape_4d(g, ss, D, 1, ss->ne[1], 1) : ss;
					int dt = st(0).dtype;
					ggml_tensor *r = as_dt(ggml_add(g, ggml_mul(g, X, c2), ggml_mul(g, rolled, s2)), dt);
					v[i] = { perm ? ggml_permute(g, r, 0, 2, 1, 3) : r, dt };
					return true;
				}
			}
		}
		ggml_tensor *x = f32(cont(O(0).t)), *cs = f32(cont(O(1).t)), *sn = f32(cont(O(2).t));
		int64_t D = x->ne[0], rd = attr_i(s, "rotary_dim", 0);
		if (!rd) rd = D;
		auto cols = [&](ggml_tensor *t, int64_t from, int64_t n) {   /* features from .. from + n - 1 */
			return ggml_cont(g, ggml_view_4d(g, t, n, t->ne[1], t->ne[2], t->ne[3], t->nb[1], t->nb[2], t->nb[3], (size_t)from * t->nb[0]));
		};
		ggml_tensor *xr = rd == D ? x : cols(x, 0, rd), *rot;
		if (attr_i(s, "interleaved", 0)) {   /* pairs (x0, x1) ...: [-x1, x0 ...] */
			ggml_tensor *xp = ggml_reshape_4d(g, xr, 2, rd / 2, xr->ne[1], xr->ne[2] * xr->ne[3]);
			rot = ggml_reshape_4d(g, ggml_concat(g, ggml_neg(g, cols(xp, 1, 1)), cols(xp, 0, 1), 0), rd, xr->ne[1], xr->ne[2], xr->ne[3]);
		} else rot = ggml_concat(g, ggml_neg(g, cols(xr, rd / 2, rd - rd / 2)), cols(xr, 0, rd / 2), 0);
		ggml_tensor *r = ggml_add(g, ggml_mul(g, xr, cs), ggml_mul(g, rot, sn));
		int dt = st(0).dtype;
		if (dt != SK_FLOAT32) r = f32(as_dt(r, dt));
		if (rd != D) r = ggml_concat(g, r, cols(x, rd, D - rd), 0);
		v[i] = { as_dt(r, dt), dt };
		return true;
	}
	case SKOP_ATTENTION: {   /* q [B, Hq, Tq, D], k [B, Hk, S, D], v [B, Hk, S, Dv]: ggml's flash attention, scores and softmax in Float32 */
		const sk_step &qs = st(0), &vs = st(2);
		int64_t B = qs.dims[0], H = qs.dims[1], T = qs.dims[2], Dv = vs.dims[3];
		int dt = qs.dtype;
		float scale = (float)attr_f(s, "scale", 1.0 / std::sqrt((double)qs.dims[3]));
		ggml_tensor *q = nullptr, *k = cont(O(1).t), *vv = cont(O(2).t), *vinv = nullptr;   /* (compiler 4: q's Float32 copy where it is read, below) */
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* many queries without a mask (a UNet's or a DiT's attention over an image's positions; compiler 4: causal too, a training step's, keys at least
		 * the queries): the plugin's fused kernel (vision.cu), from a block of queries (64) on; fewer, or a mask: ggml's flash attention as before.
		 * The kernel scales v itself (VisOp::v_scale: a power of two, exact) where attention_v_scaled made a scaled copy */
		const bool causal = attr_i(s, "causal", 0) != 0;
		const bool vis_path = cuda && pl->vis_attn && s.noperands == 3 && attr_f(s, "softcap", 0.0) == 0 && (!causal || st(1).dims[2] >= T) && T >= 64 && Dv == qs.dims[3]
			&& skein_vision_attention_has(Dv) && H * T * Dv <= INT32_MAX && st(1).dims[1] * st(1).dims[2] * Dv <= INT32_MAX;
#else
		const bool vis_path = false;
#endif
		if (!vis_path) {   /* (compiler 4) on ggml-cuda v scaled where it lies (attn_view: a slice of a fused qkv product split into heads), no copy first */
			int64_t lay[3];
			ggml_tensor *vw = cuda && getenv("SKEIN_GGML_NO_ATTN_VIEWS") == nullptr ? attn_view(O(2).t, lay) : nullptr;
			ggml_tensor *sv = attention_v_scaled(vw ? vw : vv, sk_step_precision(p, &s), &vinv);
			if (vinv || !vw) vv = sv;
		}
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (vis_path) {
			VisOp op;
			op.kind = VIS_ATTENTION; op.B = B; op.Hq = H; op.Hk = st(1).dims[1]; op.T = T; op.Sk = st(1).dims[2]; op.D = Dv; op.attn_scale = scale;
			op.causal = causal;
			op.attn_bf16 = sk_step_precision(p, &s) <= SK_PRECISION_MEDIUM && qs.dtype != SK_FLOAT16 && !low16;   /* (low16: the model's lower dtype is Float16, libskein's sk_program_low_dtype(): the Float16 kernels; compiler 4, decision: as the gradient's) */
			op.v_scale = !op.attn_bf16 && sk_step_precision(p, &s) < SK_PRECISION_HIGHEST;
			if (!check) (op.attn_bf16 ? pl->attn_bf16 : pl->attn_scaled)++;
			/* an operand that is the permute of [B, rows, heads, D] to heads first (a model's split into heads): read where it is, no copy */
			auto rows_first = [&](ggml_tensor *t, bool &flag) {
				ggml_tensor *c = t->op == GGML_OP_CONT ? t->src[0] : t;
				if (c->op != GGML_OP_PERMUTE || c->type != GGML_TYPE_F32) return (ggml_tensor *)nullptr;
				const int32_t *ax = (const int32_t *)c->op_params;
				if (ax[0] != 0 || ax[1] != 2 || ax[2] != 1 || ax[3] != 3) return (ggml_tensor *)nullptr;
				flag = true;
				return cont(c->src[0]);
			};
			/* (compiler 4) each operand as any view of it (attn_view: a slice of a fused qkv product split into heads, read where it lies; the
			 * scaled v as it was written); else the permute of [B, rows, heads, D] as before (rows_first: a copy where its source is a view) */
			ggml_tensor *q2 = nullptr, *k2 = nullptr, *v2 = nullptr;
			/* (compiler 4, autocast) BFloat16 q, k, v (autocast's) read as they are by the BFloat16 kernel, the result written in BFloat16 where
			 * the step's dtype is */
			const bool in16 = op.attn_bf16 && !vinv && (O(0).t->type == GGML_TYPE_BF16 || O(1).t->type == GGML_TYPE_BF16 || O(2).t->type == GGML_TYPE_BF16);
			const bool out16 = op.attn_bf16 && dt == SK_BFLOAT16;
			if (in16) {
				op.io16 |= 1;
				ggml_tensor *in[3] = { bf16_of(O(0).t), bf16_of(O(1).t), bf16_of(O(2).t) }, **got[3] = { &q2, &k2, &v2 };
				for (int j = 0; j < 3; j++) if ((*got[j] = getenv("SKEIN_GGML_NO_ATTN_VIEWS") ? nullptr : attn_view(in[j], op.lay[j], GGML_TYPE_BF16)) == nullptr) { op.lay[j][0] = 0; *got[j] = cont(in[j]); }
			} else if (!getenv("SKEIN_GGML_NO_ATTN_VIEWS")) {
				ggml_tensor *in[3] = { O(0).t, O(1).t, vinv ? vv : O(2).t }, **got[3] = { &q2, &k2, &v2 };
				for (int j = 0; j < 3; j++) if ((*got[j] = attn_view(in[j], op.lay[j])) == nullptr) op.lay[j][0] = 0;
			}
			if (!q2) q2 = rows_first(O(0).t, op.q_rows_first);
			if (!k2) k2 = rows_first(O(1).t, op.k_rows_first);
			if (!v2 && !vinv) v2 = rows_first(O(2).t, op.v_rows_first);
			pl->vis_ops.push_back(op);
			pl->own_ops = true;
			if (out16) pl->vis_ops.back().io16 |= 4;
			ggml_tensor *args[3] = { q2 ? q2 : f32(cont(O(0).t)), k2 ? k2 : f32(k), v2 ? v2 : f32(vv) };
			/* (compiler 4) a gradient of this attention in the plan (attention_grad of the same q, k and v): the rows' lse kept after the result
			 * for it (VisOp::attn_lse), as FlashAttention-2's forward saves it */
			bool lse = false;
			if (op.attn_bf16 && !vinv && !check)
				for (uint32_t j = (uint32_t)i + 1; j < p->nsteps && !lse; j++) {
					const sk_step &u = p->steps[j];
					lse = u.kind == SK_STEP_OP && u.op == SKOP_ATTENTION_GRAD && u.noperands == 4 && attn_same_qkv(p, u, s)
						&& attr_i(u, "causal", 0) == attr_i(s, "causal", 0) && attr_f(u, "scale", -1.0) == attr_f(s, "scale", -1.0);
				}
			ggml_tensor *r;
			if (lse) {   /* (its own tensor, which the kernel writes: o's memory is not held for it) */
				pl->vis_ops.back().attn_lse = true;
				ggml_tensor *lt = ggml_new_tensor_1d(g, GGML_TYPE_F32, T * H * B), *args4[4] = { args[0], args[1], args[2], lt };
				r = ggml_custom_4d(g, out16 ? GGML_TYPE_BF16 : GGML_TYPE_F32, Dv, T, H, B, args4, 4, own_op_cpu, 1, &pl->vis_ops.back());
				pl->attn_fw[(int32_t)i] = { r, lt, false };
			} else r = ggml_custom_4d(g, out16 ? GGML_TYPE_BF16 : GGML_TYPE_F32, Dv, T, H, B, args, 3, own_op_cpu, 1, &pl->vis_ops.back());
			if (vinv) r = ggml_mul(g, r, vinv);
			v[i] = { as_dt(r, dt), dt };
			return true;
		}
#endif
		q = f32(cont(O(0).t));
		/* (round 86) the mask, additive Float16 [S, Tq, H or 1, B or 1]: causal (query i sees the keys j <= i + S - Tq), a leaf made once per plan and
		 * shape; a boolean mask operand log(1 - m) (0 or -inf) in the graph; both: their sum */
		const int64_t S = st(1).dims[2];
		ggml_tensor *mask = nullptr, *mf = nullptr;
		if (attr_i(s, "causal", 0)) {
			for (Aux &x : pl->aux) if (x.kind == AUX_CAUSAL && x.T == T && x.MAX == S) mask = x.t;
			if (!mask) {
				mask = fa_leaf(S, T, T);
				Aux a; a.kind = AUX_CAUSAL; a.pos_step = -1; a.t = mask; a.T = T; a.MAX = S;
				pl->aux.push_back(a);
			}
			mask = fa_rows(mask, T, 1);
		}
		if (s.noperands > 3) {
			const sk_step &ms = st(3);
			int64_t md[4] = { 1, 1, 1, 1 };   /* ours [B, H, Tq, S] */
			for (int a = 0; a < ms.ndim; a++) md[a + 4 - ms.ndim] = ms.dims[a];
			ggml_tensor *m = ggml_reshape_4d(g, f32(cont(O(3).t)), md[3], md[2], md[1], md[0]);
			m = ggml_log(g, ggml_scale_bias(g, m, -1.0f, 1.0f));   /* (true: masked, -inf) */
			if (md[3] != S || md[2] != T) m = ggml_repeat(g, m, ggml_new_tensor_4d(g, GGML_TYPE_F32, S, T, md[1], md[0]));
			if (mask) m = ggml_add(g, m, ggml_cast(g, mask, GGML_TYPE_F32));
			mf = m;
			if (const int64_t room = fa_room(T)) {   /* (made here: room after its rows, fa_room(); flash attention wants it contiguous) */
				ggml_tensor *pm = ggml_cast(g, ggml_pad(g, ggml_reshape_2d(g, m, S, ggml_nrows(m)), 0, (int)room, 0, 0), GGML_TYPE_F16);
				mask = ggml_view_4d(g, pm, S, T, m->ne[2], m->ne[3], pm->nb[1], pm->nb[1] * T, pm->nb[1] * T * m->ne[2], 0);
			} else mask = ggml_cast(g, m, GGML_TYPE_F16);
		} else if (mask && S < T) mf = ggml_cast(g, mask, GGML_TYPE_F32);   /* (causal with fewer keys than queries: the first rows see none) */
		/* a row that sees no key: NaN, as the reference's softmax of nothing (flash attention gives 0 there): log(the keys it sees) * 0, -inf * 0 */
		ggml_tensor *nan_rows = mf ? ggml_scale(g, ggml_log(g, ggml_sum_rows(g, ggml_exp(g, mf))), 0.0f) : nullptr;   /* [1, T, H or 1, B or 1]: 0, or NaN */
		/* (widen round 14) on ggml-cuda q, k and v as they are: its flash attention reads strided operands, so the permute of a model's [B, rows,
		 * heads, D] to heads first is no copy (SKEIN_GGML_NO_ATTN_VIEWS=1: copies) */
		const bool no_views = getenv("SKEIN_GGML_NO_ATTN_VIEWS") != nullptr;
		const bool views = cuda && !no_views && O(0).t->type == GGML_TYPE_F32;
		auto fa_in = [](ggml_tensor *t) { return t->op == GGML_OP_CONT && t->src[0]->op == GGML_OP_PERMUTE ? t->src[0] : t; };   /* (a copied permute: the permute) */
		ggml_tensor *o = ggml_flash_attn_ext(g, views ? fa_in(O(0).t) : q, views ? fa_in(O(1).t) : k, views && !vinv ? fa_in(O(2).t) : vv,   /* (a scaled v (archs round 14) is read as scaled) */
			 fa_mask(mask, q), scale, 0.0f, (float)attr_f(s, "softcap", 0.0));
		ggml_flash_attn_ext_set_prec(o, GGML_PREC_F32);
		if (views && !ggml_backend_supports_op(backend_of(pl->dev), o)) {
			o = ggml_flash_attn_ext(g, q, k, vv, fa_mask(mask, q), scale, 0.0f, (float)attr_f(s, "softcap", 0.0));
			ggml_flash_attn_ext_set_prec(o, GGML_PREC_F32);
		}
		if (!ggml_backend_supports_op(backend_of(pl->dev), o)) {   /* not on this device (ggml-cuda: a head dimension of 512 with Float32 keys, as an SD VAE's
			                                                         * one-head attention): the scores, their softmax and the product with v, in Float32 */
			ggml_tensor *kq = ggml_soft_max_ext(g, ggml_mul_mat(g, f32(k), q), mask, scale, 0.0f);   /* [S, T, H, B] */
			ggml_tensor *r = ggml_mul_mat(g, copy(ggml_transpose(g, f32(vv))), kq);   /* [Dv, T, H, B]: ours [B, H, T, Dv] */
			if (vinv) r = ggml_mul(g, r, vinv);
			if (nan_rows) r = ggml_add(g, r, nan_rows);
			v[i] = { as_dt(r, dt), dt };
			return true;
		}
		/* o: [Dv, H, T, B] -> ours [B, H, T, Dv]. (widen round 14) On ggml-cuda as the permuted view: a model's permute back to [B, rows, heads, Dv]
		 * is then no copy, where it was two */
		if (views && !nan_rows) {   /* (compiler 4) with a scaled v too: o scaled back where it lies (vinv [1, 1, 1, B] broadcasts), then the view */
			if (vinv) o = ggml_mul(g, o, vinv);
			v[i] = { as_dt(ggml_permute(g, o, 0, 2, 1, 3), dt), dt };
			return true;
		}
		o = copy(ggml_permute(g, o, 0, 2, 1, 3));
		if (vinv) o = ggml_mul(g, o, vinv);   /* (o is [Dv, T, H, B] after the permute: vinv [1, 1, 1, B] broadcasts) */
		if (nan_rows) o = ggml_add(g, o, nan_rows);
		v[i] = { as_dt(ggml_reshape_4d(g, o, Dv, T, H, B), dt), dt };
		return true;
	}
	case SKOP_SOFTPLUS: {
		ggml_tensor *x = f32(O(0).t);
		if (ggml_tensor *r = runs(ggml_softplus(g, cont(x)))) { v[i] = { as_dt(r, s.dtype), s.dtype }; return true; }   /* one kernel where the device has it (ggml-cuda: log(1 + exp(x)), x above 20; the decomposition's rounding) */
		ggml_tensor *e = ggml_exp(g, ggml_neg(g, ggml_abs(g, x)));
		ggml_tensor *r = ggml_add(g, ggml_relu(g, x), ggml_log(g, ggml_scale_bias(g, e, 1.0f, 1.0f)));
		v[i] = { as_dt(r, s.dtype), s.dtype };
		return true;
	}
	case SKOP_ATTENTION_KV: if (attr_i(s, "varlen", 0)) {
		/* (compiler 4, item 1+4) the flat token batch (FlashAttention's varlen, vLLM's flat batch): every token's key and value written with set_rows at
		 * its sequence's slot and its own position, then each sequence's queries over its slot. The sequences of one token (decode) R rows of one
		 * query; the others in blocks of VB consecutive queries that share their slot's key tiles (a prompt chunk is never per token). The plan's
		 * sizes are fixed for its N (R rows, NB blocks: at most ceil(len / VB) a sequence); what a run does not use reads its slot at position 0 and
		 * writes its output to a row past the N. ggml-cuda: the plugin's decode attention (attn_decode.cu) for both; elsewhere flash attention over
		 * the rows' and blocks' gathered slots */
		const sk_step &qs = st(0), &cs = st(3);
		const bool bypos = attr_i(s, "cache_layout", 0) == 1;
		const int64_t VB = 16;
		const int64_t N = qs.dims[1], H = attr_i(s, "heads", 1), Hk = attr_i(s, "kv_heads", 1), D = qs.dims[2] / H, S = cs.dims[0], MAX = bypos ? cs.dims[1] : cs.dims[2];
		/* (D rows of one query: at most one a token; NB blocks: the tokens' own and one more for each sequence of two or more, at most N / 2 of them.
		 * A pass of one decoding token is one row and one block, not R of each) */
		const int64_t R = st(5).dims[0], DR = std::min(R, N), NB = (N + VB - 1) / VB + std::min(R, N / 2);
		const int dt = qs.dtype;
		const int64_t window = attr_i(s, "window", 0);
		const float scale = (float)attr_f(s, "scale", 1.0 / std::sqrt((double)D));
		/* (compiler 4, item 1+4: the 8B's prompt of 8,192 tokens took 2,258 ms in blocks of 16 queries, 1,826 ms in pieces through flash attention)
		 * ggml-cuda: the first sequence of two or more tokens (a prompt's chunk) through ggml's flash attention over its own slot (a view whose offset is
		 * set before each run, its keys cut to the positions in use), every other token masked to one key and its result dropped; the decode attention's
		 * blocks take the rest. A pass's prompt chunk is mostly one sequence's */
		bool fa1 = false;
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* (only where the decode rows and blocks are the plugin's own kernel, below: its cache types. With BFloat16 caches (Qwen4-35B-A3B's) the
		 * blocks are ggml's flash attention over gathered slots, the member was not made, and its sequence's rows were never written) */
		fa1 = cuda && pl->attn_decode && N >= 2 && (D == 64 || D == 128 || D == 256) && H % Hk == 0 && O(3).t->type == O(4).t->type
		      && (O(3).t->type == GGML_TYPE_F16 || O(3).t->type == GGML_TYPE_F32);
#endif
		auto aux_of = [&](int kind) -> ggml_tensor * {
			const int64_t w = kind == AUX_VL_PMASK || kind == AUX_VL_DMASK || kind == AUX_VL_FMASK ? window : 0;
			const int64_t row = kind == AUX_VL_ZERO ? (int64_t)i : -1;   /* (the output's rows: each layer its own, written in place) */
			for (Aux &x : pl->aux) if (x.kind == kind && x.pos_step == s.operands[5] && x.slot_step == s.operands[6] && x.starts_step == s.operands[7] && x.N == N && x.MAX == MAX && x.hk == (bypos ? 1 : Hk) && x.window == w && x.T == VB && x.fa_first == fa1 && x.row == row
				&& (kind != AUX_VL_ZERO || x.t->ne[0] == D * H))
				return kind == AUX_VL_PMASK ? fa_rows(x.t, VB, NB) : kind == AUX_VL_DMASK ? fa_rows(x.t, 1, DR) : kind == AUX_VL_FMASK ? fa_rows(x.t, N, 1) : x.t;
			ggml_tensor *t = kind == AUX_VL_ROWS ? ggml_new_tensor_1d(in, GGML_TYPE_I64, N * (bypos ? 1 : Hk))
			               : kind == AUX_VL_DIDX || kind == AUX_VL_DSLOT ? ggml_new_tensor_1d(in, GGML_TYPE_I32, DR)
			               : kind == AUX_VL_DSP ? ggml_new_tensor_1d(in, GGML_TYPE_I32, 2 * DR)
			               : kind == AUX_VL_DOUT ? ggml_new_tensor_1d(in, GGML_TYPE_I64, DR)
			               : kind == AUX_VL_PIDX ? ggml_new_tensor_1d(in, GGML_TYPE_I32, NB * VB)
			               : kind == AUX_VL_PSLOT ? ggml_new_tensor_1d(in, GGML_TYPE_I32, NB)
			               : kind == AUX_VL_PSP ? ggml_new_tensor_1d(in, GGML_TYPE_I32, 2 * NB)
			               : kind == AUX_VL_POUT ? ggml_new_tensor_1d(in, GGML_TYPE_I64, NB * VB)
			               : kind == AUX_VL_ZERO ? ggml_new_tensor_2d(in, GGML_TYPE_F32, D * H, N + 1)
			               : kind == AUX_VL_FOUT ? ggml_new_tensor_1d(in, GGML_TYPE_I64, N)
			               : kind == AUX_VL_PMASK ? fa_leaf(MAX, VB * NB, VB) : kind == AUX_VL_FMASK ? fa_leaf(MAX, N, N) : fa_leaf(MAX, DR, 1);
			ggml_set_input(t);
			/* (compiler 4) a plan of a count below its bound: its layers' output rows in the bound plan's (rows of each pass are written before they are
			 * read; the two plans never run at once). Each plan of a count held its own, [D * H, N + 1] Float32 a layer in its inputs' memory: the 8B's
			 * 70 counts of a Generator's ladder held 19.5 GB of them */
			if (kind == AUX_VL_ZERO && pl->from)
				for (const Aux &x : pl->from->aux)
					if (x.kind == AUX_VL_ZERO && x.row == row && x.t->ne[0] == t->ne[0] && x.t->ne[1] >= t->ne[1] && x.t->data) { t->data = x.t->data; t->buffer = x.t->buffer; break; }
			Aux a; a.kind = kind; a.pos_step = s.operands[5]; a.slot_step = s.operands[6]; a.starts_step = s.operands[7]; a.t = t; a.T = VB; a.MAX = MAX; a.N = N; a.R = R; a.NB = NB; a.S = S; a.D = DR; a.fa_first = fa1;
			a.hk = bypos ? 1 : Hk; a.bypos = bypos; a.window = w; a.row = row;
			pl->aux.push_back(a);
			return kind == AUX_VL_PMASK ? fa_rows(t, VB, NB) : kind == AUX_VL_DMASK ? fa_rows(t, 1, DR) : kind == AUX_VL_FMASK ? fa_rows(t, N, 1) : t;
		};
		ggml_tensor *rows = aux_of(AUX_VL_ROWS);
		auto write = [&](int j, ggml_tensor *pool) {   /* the N tokens' keys (values) into the pool, as rows of D * Hk (positions) or D (heads) */
			/* (a Float32 key or value cast to a Float16 pool, the cast read by nothing else: set_rows converts it, no copy node, as the slot path's
			 * write below. The 8B's pass of one token launched 72 such copies, two a layer) */
			const sk_step &c = p->steps[s.operands[j]];
			const bool as_f32_src = c.kind == SK_STEP_OP && c.op == SKOP_CAST && c.dtype == SK_FLOAT16 && uses[s.operands[j]] == 1 && p->steps[c.operands[0]].dtype == SK_FLOAT32
				&& st(j + 2).dtype == SK_FLOAT16 && v[c.operands[0]].t && v[c.operands[0]].t->type == GGML_TYPE_F32 && !getenv("SKEIN_GGML_SLOT_CAST_COPY");
			ggml_tensor *x = cont(as_f32_src ? v[c.operands[0]].t : O(j).t);   /* [Hk * D, N, 1] */
			ggml_tensor *src = bypos ? ggml_reshape_2d(g, x, D * Hk, N) : ggml_reshape_2d(g, x, D, Hk * N);
			ggml_tensor *a = bypos ? ggml_reshape_2d(g, pool, D * Hk, MAX * S) : ggml_reshape_2d(g, pool, D, Hk * MAX * S);
			ggml_tensor *r = runs(ggml_set_rows(g, a, (src->type == GGML_TYPE_F16 && a->type == GGML_TYPE_F16) || src->type == GGML_TYPE_F32 ? src : f32(src), rows));
			if (!r) r = ggml_set_rows(g, a, f32(src), rows);
			return r;
		};
		ggml_tensor *kc = write(1, O(3).t), *vc = write(2, O(4).t);
		ggml_tensor *qa = ggml_reshape_2d(g, f32(cont(O(0).t)), D * H, N);
		ggml_tensor *od = nullptr, *op2 = nullptr;   /* [D * H, R], [D * H, NB * VB] */
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (cuda && pl->attn_decode && (D == 64 || D == 128 || D == 256) && H % Hk == 0 && kc->type == vc->type && (kc->type == GGML_TYPE_F16 || kc->type == GGML_TYPE_F32)
			&& MAX < (1LL << 30) / std::max<int64_t>(1, Hk * D)) {
			auto own = [&](ggml_tensor *qx, int64_t T, int64_t B, ggml_tensor *sp) {
				AdOp op;
				op.D = (int)D; op.H = (int)H; op.Hk = (int)Hk; op.T = (int)T; op.window = (int)window; op.MAX = MAX; op.scale = scale; op.f16 = kc->type == GGML_TYPE_F16;
				op.s_slot = MAX * Hk * D; op.s_pos = bypos ? Hk * D : D; op.s_head = bypos ? D : MAX * D;
				pl->ad_ops.push_back(op);
				ggml_tensor *args[4] = { ggml_reshape_3d(g, qx, D * H, T, B), kc, vc, sp };
				pl->own_ops = true;
				return ggml_reshape_2d(g, ggml_custom_4d(g, GGML_TYPE_F32, D * H, T, B, 1, args, 4, own_op_cpu, 1, &pl->ad_ops.back()), D * H, T * B);
			};
			if (N == 1) {   /* (a pass of one token: one decode row, the token's own; no gathers, no blocks, no output rows to place: the 8B's
			                 * pass of one token launched 7 more nodes a layer than the slot path's step, 4.4 ms a token against 4.1) */
				od = own(qa, 1, 1, aux_of(AUX_VL_DSP));
				res[i] = { { as_dt(ggml_reshape_4d(g, od, D * H, N, 1, 1), dt), dt }, { ggml_reshape_4d(g, kc, O(3).t->ne[0], O(3).t->ne[1], O(3).t->ne[2], O(3).t->ne[3]), st(3).dtype },
					{ ggml_reshape_4d(g, vc, O(4).t->ne[0], O(4).t->ne[1], O(4).t->ne[2], O(4).t->ne[3]), st(4).dtype } };
				for (InSpec &is : pl->ins) if (is.step == s.operands[3] || is.step == s.operands[4]) is.alias_target = true;
				return true;
			}
			od = own(ggml_get_rows(g, qa, aux_of(AUX_VL_DIDX)), 1, DR, aux_of(AUX_VL_DSP));
			ggml_tensor *pq = ggml_get_rows(g, qa, aux_of(AUX_VL_PIDX));
			op2 = own(pq, VB, NB, aux_of(AUX_VL_PSP));
			/* (the blocks: only in a pass with a sequence of two or more tokens the flash member below does not take) */
			const int64_t need = fa1 ? 2 : 1;
			for (auto [t, axis] : { std::pair<ggml_tensor *, int>{ pq, 1 }, { op2->src[0] ? op2->src[0] : op2, 2 }, { op2, 1 } }) {
				LenView lv{ t, axis, s.operands[5], true, 0, t->ne[axis] }; lv.starts_step = s.operands[7]; lv.prompts = need; pl->len_views.push_back(lv);
			}
		}
		ggml_tensor *of = nullptr;   /* [D * H, N]: the first prompt sequence's tokens (fa1) */
		if (od && fa1) {
			const size_t es = ggml_element_size(kc), slot_bytes = (size_t)(MAX * Hk * D) * es;
			auto sview = [&](ggml_tensor *c) {   /* [D, MAX, Hk, 1] of that sequence's slot */
				ggml_tensor *vw = bypos ? ggml_view_4d(g, c, D, MAX, Hk, 1, (size_t)(D * Hk) * es, (size_t)D * es, slot_bytes, 0)
				                        : ggml_view_4d(g, c, D, MAX, Hk, 1, (size_t)D * es, (size_t)(MAX * D) * es, slot_bytes, 0);
				SlotView sv; sv.view = vw; sv.slot_step = s.operands[6]; sv.b = 0; sv.stride = slot_bytes; sv.starts_step = s.operands[7];
				pl->slot_views.push_back(sv);
				return vw;
			};
			ggml_tensor *fk = sview(kc), *fv = sview(vc), *fm = aux_of(AUX_VL_FMASK);
			if (pl->attn_len && MAX > 256) {   /* (the keys in use: up to the sequence's end, rounded up to 256) */
				fk = ggml_view_4d(g, fk, fk->ne[0], fk->ne[1], fk->ne[2], fk->ne[3], fk->nb[1], fk->nb[2], fk->nb[3], 0);
				fv = ggml_view_4d(g, fv, fv->ne[0], fv->ne[1], fv->ne[2], fv->ne[3], fv->nb[1], fv->nb[2], fv->nb[3], 0);
				fm = ggml_view_4d(g, fm, fm->ne[0], fm->ne[1], fm->ne[2], fm->ne[3], fm->nb[1], fm->nb[2], fm->nb[3], 0);
				for (ggml_tensor *t : { fk, fv }) { LenView lv{ t, 1, s.operands[5], true, 0, MAX }; lv.starts_step = s.operands[7]; pl->len_views.push_back(lv); }
				LenView lm{ fm, 0, s.operands[5], true, 0, MAX }; lm.starts_step = s.operands[7]; pl->len_views.push_back(lm);
			}
			ggml_tensor *q4 = ggml_reshape_4d(g, qa, D, H, N, 1);
			ggml_tensor *ob = ggml_flash_attn_ext(g, ggml_permute(g, q4, 0, 2, 1, 3), fk, fv, fm, scale, 0.0f, 0.0f);
			ggml_flash_attn_ext_set_prec(ob, GGML_PREC_F32);   /* [D, H, N, 1] */
			if (!ggml_backend_supports_op(backend_of(pl->dev), ob)) return false;   /* (ggml-cuda has it for these head sizes; the blocks were made without that sequence) */
			of = ggml_reshape_2d(g, ob, D * H, N);
			for (auto [t, axis] : { std::pair<ggml_tensor *, int>{ ob, 2 }, { of, 1 } }) {   /* (only in a pass with a sequence of two or more tokens) */
				LenView lv{ t, axis, s.operands[5], true, 0, N }; lv.starts_step = s.operands[7]; lv.prompts = 1; pl->len_views.push_back(lv);
			}
		}
#endif
		if (!od) {   /* flash attention over gathered slots: R rows of one query, NB blocks of VB, each with its own mask */
			const int64_t se = D * MAX * Hk;
			auto gather = [&](ggml_tensor *c, ggml_tensor *ix, int64_t B) {
				ggml_tensor *r = ggml_get_rows(g, ggml_reshape_2d(g, c, se, S), ix);   /* [D * MAX * Hk, B] */
				return bypos ? ggml_view_4d(g, r, D, MAX, Hk, B, (size_t)(D * Hk) * r->nb[0], (size_t)D * r->nb[0], r->nb[1], 0) : ggml_reshape_4d(g, r, D, MAX, Hk, B);
			};
			auto flash = [&](ggml_tensor *qx, int64_t T, int64_t B, ggml_tensor *ix, ggml_tensor *m) {
				ggml_tensor *q4 = ggml_reshape_4d(g, qx, D, H, T, B);
				ggml_tensor *o = ggml_flash_attn_ext(g, ggml_permute(g, q4, 0, 2, 1, 3), gather(kc, ix, B), gather(vc, ix, B), m, scale, 0.0f, 0.0f);
				ggml_flash_attn_ext_set_prec(o, GGML_PREC_F32);   /* [D, H, T, B] */
				return ggml_reshape_2d(g, o, D * H, T * B);
			};
			od = flash(ggml_get_rows(g, qa, aux_of(AUX_VL_DIDX)), 1, DR, aux_of(AUX_VL_DSLOT), aux_of(AUX_VL_DMASK));
			op2 = flash(ggml_get_rows(g, qa, aux_of(AUX_VL_PIDX)), VB, NB, aux_of(AUX_VL_PSLOT), aux_of(AUX_VL_PMASK));
		}
		ggml_tensor *o = ggml_set_rows(g, aux_of(AUX_VL_ZERO), od, aux_of(AUX_VL_DOUT));
		o = ggml_set_rows(g, o, op2, aux_of(AUX_VL_POUT));
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (of) o = ggml_set_rows(g, o, of, aux_of(AUX_VL_FOUT));
#endif
		o = ggml_view_2d(g, o, D * H, N, o->nb[1], 0);
		res[i] = { { as_dt(ggml_reshape_4d(g, cont(o), D * H, N, 1, 1), dt), dt }, { ggml_reshape_4d(g, kc, O(3).t->ne[0], O(3).t->ne[1], O(3).t->ne[2], O(3).t->ne[3]), st(3).dtype },
			{ ggml_reshape_4d(g, vc, O(4).t->ne[0], O(4).t->ne[1], O(4).t->ne[2], O(4).t->ne[3]), st(4).dtype } };
		for (InSpec &is : pl->ins) if (is.step == s.operands[3] || is.step == s.operands[4]) is.alias_target = true;
		return true;
	} else if (s.noperands - (attr_i(s, "sinks", 0) ? 1 : 0) > 6) {   /* slot pools [S, Hk, MAX, D] (or [S, MAX, Hk, D]), per row b its position and slot (read on the host): the new keys
	                                                    * and values with set_rows at rows the run computes, then flash attention per row over a view of its slot (its offset
	                                                    * set before each run) with its own mask */
		const sk_step &qs = st(0), &cs = st(3);
		bool bypos = attr_i(s, "cache_layout", 0) == 1;
		int64_t B = qs.dims[0], T = qs.dims[1], H = attr_i(s, "heads", 1), Hk = attr_i(s, "kv_heads", 1), D = qs.dims[2] / H, S = cs.dims[0], MAX = bypos ? cs.dims[1] : cs.dims[2];
		int dt = qs.dtype;
		int64_t window = attr_i(s, "window", 0);
		auto aux_of = [&](int kind, int64_t row) -> ggml_tensor * {   /* (the rows: one tensor; the masks: one per row, each a tensor of its own (aligned for every device)) */
			const int64_t mrows = row < 0 ? B : 1;   /* (a mask: the rows' of every row, row -1, or of one; with fa_room() after them) */
			for (Aux &x : pl->aux) if (x.kind == kind && x.pos_step == s.operands[5] && x.slot_step == s.operands[6] && x.T == T && x.MAX == MAX && x.B == B && x.hk == (bypos ? 1 : Hk) && x.row == row && x.window == (kind == AUX_SLOT_MASK ? window : 0)) return kind == AUX_SLOT_MASK ? fa_rows(x.t, T, mrows) : x.t;
			ggml_tensor *t = kind == AUX_SLOT_ROWS ? ggml_new_tensor_1d(in, GGML_TYPE_I64, B * T * (bypos ? 1 : Hk))
			               : kind == AUX_SLOT_IDX ? ggml_new_tensor_1d(in, GGML_TYPE_I32, B)
			               : kind == AUX_SLOT_POS ? ggml_new_tensor_1d(in, GGML_TYPE_I32, 2 * B)
			               : fa_leaf(MAX, T * mrows, T);   /* (row -1: every row's mask) */
			ggml_set_input(t);
			Aux a; a.kind = kind; a.pos_step = s.operands[5]; a.slot_step = s.operands[6]; a.t = t; a.T = T; a.MAX = MAX; a.B = B; a.hk = bypos ? 1 : Hk; a.bypos = bypos; a.window = kind == AUX_SLOT_MASK ? window : 0; a.pad = T; a.row = row;
			pl->aux.push_back(a);
			return kind == AUX_SLOT_MASK ? fa_rows(t, T, mrows) : t;
		};
		ggml_tensor *rows = aux_of(AUX_SLOT_ROWS, -1);
		auto write = [&](int j, ggml_tensor *pool) {   /* the T new rows of every row b into the pool, as rows of D * Hk (positions) or D (heads) */
			/* (compiler round 7) a Float32 key or value cast to a Float16 pool, the cast read by nothing else: set_rows converts it (the same
			 * rounding, to nearest even), no copy node, as attention_kv's cache above. A decode step of Qwen3-0.6B launched 56 such
			 * copies, two a layer. SKEIN_GGML_SLOT_CAST_COPY=1: the copy, as before */
			const sk_step &c = p->steps[s.operands[j]];
			const bool as_f32_src = c.kind == SK_STEP_OP && c.op == SKOP_CAST && c.dtype == SK_FLOAT16 && uses[s.operands[j]] == 1 && p->steps[c.operands[0]].dtype == SK_FLOAT32
				&& st(j + 2).dtype == SK_FLOAT16 && v[c.operands[0]].t && v[c.operands[0]].t->type == GGML_TYPE_F32 && !getenv("SKEIN_GGML_SLOT_CAST_COPY");
			ggml_tensor *x = cont(as_f32_src ? v[c.operands[0]].t : O(j).t);   /* [Hk * D, T, B] */
			ggml_tensor *src = bypos ? ggml_reshape_2d(g, x, D * Hk, T * B) : ggml_reshape_2d(g, x, D, Hk * T * B);
			ggml_tensor *a = bypos ? ggml_reshape_2d(g, pool, D * Hk, MAX * S) : ggml_reshape_2d(g, pool, D, Hk * MAX * S);
			ggml_tensor *r = runs(ggml_set_rows(g, a, (src->type == GGML_TYPE_F16 && a->type == GGML_TYPE_F16) || src->type == GGML_TYPE_F32 ? src : f32(src), rows));
			if (!r) r = ggml_set_rows(g, a, f32(src), rows);
			return r;
		};
		ggml_tensor *kc = write(1, O(3).t), *vc = write(2, O(4).t);
		size_t es = ggml_element_size(kc), slot_bytes = (size_t)(MAX * Hk * D) * es;
		auto slot_view = [&](ggml_tensor *c, int64_t b) {   /* [D, MAX, Hk, 1] of the slot (strides of the layout) */
			ggml_tensor *vw = bypos ? ggml_view_4d(g, c, D, MAX, Hk, 1, (size_t)(D * Hk) * es, (size_t)D * es, slot_bytes, 0)
			                        : ggml_view_4d(g, c, D, MAX, Hk, 1, (size_t)D * es, (size_t)(MAX * D) * es, slot_bytes, 0);
			SlotView sv; sv.view = vw; sv.slot_step = s.operands[6]; sv.b = b; sv.stride = slot_bytes;
			pl->slot_views.push_back(sv);
			return vw;
		};
		ggml_tensor *q4 = ggml_reshape_4d(g, cont(O(0).t), D, H, T, B), *o = nullptr;
		float scale = (float)attr_f(s, "scale", 1.0 / std::sqrt((double)D));
		ggml_tensor *snk = attr_i(s, "sinks", 0) ? f32(cont(O(s.noperands - 1).t)) : nullptr;   /* (gpt-oss) a sink logit per query head */
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (cuda && pl->attn_decode && !snk && T <= 16 && (D == 64 || D == 128 || D == 256) && H % Hk == 0 && kc->type == vc->type && (kc->type == GGML_TYPE_F16 || kc->type == GGML_TYPE_F32)
			&& MAX < (1LL << 30) / std::max<int64_t>(1, Hk * D)) {
			/* (round 93) the plugin's own decode attention (attn_decode.cu): each row's keys and values read in its slot up to its filled length, no gather;
			 * the key head read once for its query heads; split-KV with a fold. The set_rows results (kc, vc) as its sources: after the new rows */
			AdOp op;
			op.D = (int)D; op.H = (int)H; op.Hk = (int)Hk; op.T = (int)T; op.window = (int)window; op.MAX = MAX; op.scale = scale; op.f16 = kc->type == GGML_TYPE_F16;
			op.s_slot = MAX * Hk * D; op.s_pos = bypos ? Hk * D : D; op.s_head = bypos ? D : MAX * D;
			pl->ad_ops.push_back(op);
			ggml_tensor *qa = ggml_reshape_3d(g, f32(q4), D * H, T, B);
			ggml_tensor *args[4] = { qa, kc, vc, aux_of(AUX_SLOT_POS, -1) };
			o = ggml_custom_4d(g, GGML_TYPE_F32, D * H, T, B, 1, args, 4, own_op_cpu, 1, &pl->ad_ops.back());
			pl->own_ops = true;
		}
#endif
		if (B > 1 && !o) {   /* several rows: their slots gathered ([D, MAX, Hk, B], Float32) and one flash attention over them, each row with its own mask.
			            * Round 84: per row, a decode step of 32 sequences of Qwen3.5-0.8B ran 192 flash attentions, 4.6 of its 21 ms on ggml-cuda */
			const int64_t se = D * MAX * Hk;
			ggml_tensor *ix = aux_of(AUX_SLOT_IDX, -1);
			auto gather = [&](ggml_tensor *c) {
				ggml_tensor *r = ggml_get_rows(g, ggml_reshape_2d(g, c, se, S), ix);   /* [D * MAX * Hk, B] */
				if (cuda && c->type == GGML_TYPE_F16) {   /* (round 89) gathered as the pool holds them: ggml's GET_ROWS makes Float32, which flash attention then
					                                     * converted back to Float16 (Qwen3.5-0.8B at 32 rows: 0.36 ms of gathering and 0.33 ms of conversion a step);
					                                     * ggml-cuda's kernel writes Float16 as well */
					r->type = GGML_TYPE_F16;
					r->nb[0] = 2; r->nb[1] = r->nb[0] * (size_t)r->ne[0]; r->nb[2] = r->nb[1] * (size_t)r->ne[1]; r->nb[3] = r->nb[2] * (size_t)r->ne[2];
				}
				return bypos ? ggml_view_4d(g, r, D, MAX, Hk, B, (size_t)(D * Hk) * r->nb[0], (size_t)D * r->nb[0], r->nb[1], 0) : ggml_reshape_4d(g, r, D, MAX, Hk, B);
			};
			ggml_tensor *gk = gather(kc), *gv = gather(vc), *gm = aux_of(AUX_SLOT_MASK, -1);
			if (pl->attn_len && MAX > 256 && !metal) {   /* (round 91) the keys in use: up to the furthest row's (LenView); not on ggml-metal (below) */
				gk = ggml_view_4d(g, gk, gk->ne[0], gk->ne[1], gk->ne[2], gk->ne[3], gk->nb[1], gk->nb[2], gk->nb[3], 0);
				gv = ggml_view_4d(g, gv, gv->ne[0], gv->ne[1], gv->ne[2], gv->ne[3], gv->nb[1], gv->nb[2], gv->nb[3], 0);
				gm = ggml_view_4d(g, gm, gm->ne[0], gm->ne[1], gm->ne[2], gm->ne[3], gm->nb[1], gm->nb[2], gm->nb[3], 0);
				for (ggml_tensor *t : { gk, gv }) pl->len_views.push_back(LenView{ t, 1, s.operands[5], true, T, MAX });
				pl->len_views.push_back(LenView{ gm, 0, s.operands[5], true, T, MAX });
				if (!cuda && !cpu) gm = ggml_cont(g, gm);   /* (round 100: ggml-vulkan reads the mask's rows at their length; below) */
			}
			ggml_tensor *ob = ggml_flash_attn_ext(g, f32(ggml_permute(g, q4, 0, 2, 1, 3)), gk, gv, gm, scale, 0.0f, (float)attr_f(s, "softcap", 0.0));
			ggml_flash_attn_ext_set_prec(ob, GGML_PREC_F32);   /* [D, H, T, B] */
			if (snk) ggml_flash_attn_ext_add_sinks(ob, snk);
			if (ggml_backend_supports_op(backend_of(pl->dev), ob)) o = ob;
		}
		const bool batched = o != nullptr;   /* (or the own decode attention's) */
		for (int64_t b = 0; b < B && !batched; b++) {
			ggml_tensor *qb = ggml_permute(g, ggml_view_4d(g, q4, D, H, T, 1, q4->nb[1], q4->nb[2], q4->nb[3], (size_t)b * q4->nb[3]), 0, 2, 1, 3);   /* [D, T, H, 1] */
			ggml_tensor *mb = aux_of(AUX_SLOT_MASK, b);
			ggml_tensor *ob = ggml_flash_attn_ext(g, as_dt(qb, SK_FLOAT32), slot_view(kc, b), slot_view(vc, b), mb, scale, 0.0f, (float)attr_f(s, "softcap", 0.0));
			ggml_flash_attn_ext_set_prec(ob, GGML_PREC_F32);   /* [D, H, T, 1] */
			if (snk) ggml_flash_attn_ext_add_sinks(ob, snk);
			o = o ? ggml_concat(g, o, ob, 3) : ob;
		}
		res[i] = { { as_dt(ggml_reshape_4d(g, o, D * H, T, B, 1), dt), dt }, { ggml_reshape_4d(g, kc, O(3).t->ne[0], O(3).t->ne[1], O(3).t->ne[2], O(3).t->ne[3]), st(3).dtype },
			{ ggml_reshape_4d(g, vc, O(4).t->ne[0], O(4).t->ne[1], O(4).t->ne[2], O(4).t->ne[3]), st(4).dtype } };
		for (InSpec &is : pl->ins) if (is.step == s.operands[3] || is.step == s.operands[4]) is.alias_target = true;
		return true;
	} else {
		const sk_step &qs = st(0), &cs = st(3);
		bool bypos = attr_i(s, "cache_layout", 0) == 1;   /* positions: the caches [B, MAX, Hk, D] (ggml [D, Hk, MAX, B]), a position's row of all heads */
		int64_t B = qs.dims[0], T = qs.dims[1], H = attr_i(s, "heads", 1), Hk = attr_i(s, "kv_heads", 1), D = qs.dims[2] / H, MAX = bypos ? cs.dims[1] : cs.dims[2];
		int dt = qs.dtype;
		if (bypos && B != 1) return no("attention_kv: the positions cache layout for one sequence");
		/* the new keys and values written at rows pos .. pos + T - 1 of the caches (the cache leaves are bound to the output memory) */
		/* (one rows tensor and one mask per position and shape: every layer of the plan shares them, one upload each per run) */
		int64_t window = attr_i(s, "window", 0);
		auto aux_of = [&](int kind, int64_t pad) -> ggml_tensor * {
			int64_t w = kind == AUX_MASK ? window : 0;
			for (Aux &x : pl->aux) if (x.kind == kind && x.pos_step == s.operands[5] && x.T == T && x.MAX == MAX && x.pad == pad && x.window == w) return kind == AUX_MASK ? fa_rows(x.t, pad, 1) : x.t;
			ggml_tensor *t = kind == AUX_ROWS ? ggml_new_tensor_1d(in, GGML_TYPE_I64, T) : fa_leaf(MAX, pad, pad);
			ggml_set_input(t);
			Aux a; a.kind = kind; a.pos_step = s.operands[5]; a.t = t; a.T = T; a.MAX = MAX; a.pad = pad; a.window = w;
			pl->aux.push_back(a);
			return kind == AUX_MASK ? fa_rows(t, pad, 1) : t;
		};
		ggml_tensor *rows = aux_of(AUX_ROWS, 0);
		/* a Float32 key or value cast to a Float16 cache, read by nothing else: set_rows converts it (the same rounding, to nearest even), no copy */
		auto kv = [&](int j) -> ggml_tensor * {
			const sk_step &c = p->steps[s.operands[j]];
			if (c.kind == SK_STEP_OP && c.op == SKOP_CAST && c.dtype == SK_FLOAT16 && uses[s.operands[j]] == 1 && p->steps[c.operands[0]].dtype == SK_FLOAT32
				&& st(j + 2).dtype == SK_FLOAT16 && v[c.operands[0]].t && v[c.operands[0]].t->type == GGML_TYPE_F32) return v[c.operands[0]].t;
			return O(j).t;
		};
		auto rows_src = [&](ggml_tensor *x, ggml_tensor *cache) { return (x->type == GGML_TYPE_F16 && cache->type == GGML_TYPE_F16) || x->type == GGML_TYPE_F32 ? x : f32(x); };   /* (Float16 into a Float16 cache as it is: the same values; ggml's set_rows reads only Float32 and Float16 sources (it asserts): BFloat16 into a BFloat16 cache through Float32) */
		ggml_tensor *kc, *vc, *kf = nullptr, *vf = nullptr;   /* (kf, vf: the caches as flash attention reads them, [D, MAX, Hk, B]) */
		if (bypos) {   /* rows of D * Hk: the new keys as a flat view of the rope that made them (ggml fuses rope, view and set_rows: ROPE_VIEW_SET_ROWS) */
			auto flat = [&](ggml_tensor *x) -> ggml_tensor * {
				ggml_tensor *r = x;
				while (r->op == GGML_OP_RESHAPE || r->op == GGML_OP_VIEW || r->op == GGML_OP_PERMUTE) r = r->src[0];
				if (ggml_is_contiguous(x) && r->op == GGML_OP_ROPE && ggml_is_contiguous(r) && r->ne[0] == D && r->ne[1] == Hk && r->ne[2] == T && ggml_nbytes(r) == ggml_nbytes(x) && !x->view_offs)
					return ggml_view_2d(g, r, D * Hk, T, r->nb[2], 0);
				return ggml_reshape_2d(g, cont(x), D * Hk, T);
			};
			ggml_tensor *k2 = flat(kv(1)), *v2 = flat(kv(2));
			auto rows_of = [&](ggml_tensor *c) { return c->op == GGML_OP_RESHAPE && c->src[0]->op == GGML_OP_NONE && ggml_n_dims(c->src[0]) == 2 ? c->src[0] : ggml_reshape_2d(g, c, D * Hk, MAX); };
			ggml_tensor *kd = rows_of(O(3).t), *vd = rows_of(O(4).t);
			kc = runs(ggml_set_rows(g, kd, rows_src(k2, kd), rows));
			if (!kc) kc = ggml_set_rows(g, kd, f32(k2), rows);
			if (gf) ggml_build_forward_expand(gf, kc);   /* (now: the rope, its view and this set_rows next to each other, as ggml fuses them) */
			vc = runs(ggml_set_rows(g, vd, rows_src(v2, vd), rows));
			if (!vc) vc = ggml_set_rows(g, vd, f32(v2), rows);
			kc = ggml_reshape_4d(g, kc, D, Hk, MAX, B);
			vc = ggml_reshape_4d(g, vc, D, Hk, MAX, B);
			kf = ggml_permute(g, kc, 0, 2, 1, 3);
			vf = ggml_permute(g, vc, 0, 2, 1, 3);
		} else {
			ggml_tensor *k4 = ggml_reshape_4d(g, cont(kv(1)), D, Hk, T, B), *v4 = ggml_reshape_4d(g, cont(kv(2)), D, Hk, T, B);
			k4 = ggml_permute(g, k4, 0, 2, 1, 3);   /* [D, T, Hk, B]: set_rows reads it through its strides */
			v4 = ggml_permute(g, v4, 0, 2, 1, 3);
			kc = runs(ggml_set_rows(g, O(3).t, rows_src(k4, O(3).t), rows)), vc = runs(ggml_set_rows(g, O(4).t, rows_src(v4, O(4).t), rows));
			if (!kc) kc = ggml_set_rows(g, O(3).t, f32(k4), rows);
			if (!vc) vc = ggml_set_rows(g, O(4).t, f32(v4), rows);
			kf = kc; vf = vc;
		}
		/* the mask: key m visible to the query at p + i when m <= p + i (and p + i - m < window with one; Float16, rows padded as the kernels want) */
		int64_t pad = T;   /* no padding of the rows in this ggml */
		ggml_tensor *mask = aux_of(AUX_MASK, pad);
		/* (round 100) not on ggml-metal: its flash attention over the cut views (keys and values of fewer positions than the cache, the cut
		 * mask) was wrong at a sequence's start (Float32 by 0.47, BFloat16 NaN; tests/ggml/attention_len_bf16.phpt): the whole cache there */
		if (pl->attn_len && MAX > 256 && !metal) {   /* (round 91) the keys in use (LenView), the views made whole and cut before each run */
			kf = ggml_view_4d(g, kf, kf->ne[0], kf->ne[1], kf->ne[2], kf->ne[3], kf->nb[1], kf->nb[2], kf->nb[3], 0);
			vf = ggml_view_4d(g, vf, vf->ne[0], vf->ne[1], vf->ne[2], vf->ne[3], vf->nb[1], vf->nb[2], vf->nb[3], 0);
			mask = ggml_view_4d(g, mask, mask->ne[0], mask->ne[1], 1, 1, mask->nb[1], cuda ? 0 : mask->nb[1] * mask->ne[1], cuda ? 0 : mask->nb[1] * mask->ne[1], 0);   /* (cuda: fa_mask()'s strides, as LenView cuts this view itself) */
			for (ggml_tensor *t : { kf, vf }) pl->len_views.push_back(LenView{ t, 1, s.operands[5], false, T, MAX });
			pl->len_views.push_back(LenView{ mask, 0, s.operands[5], false, T, MAX });
			/* (round 100) ggml-vulkan's flash attention reads the mask's rows at their length, not its row stride: of a cut mask (positions in use
			 * fewer than the cache's) it read other rows' columns (a prefill chunk at the start of a cache of 2,048: off by 0.5). A contiguous copy of
			 * the cut there; ggml-cuda and ggml-cpu read the strides */
			if (!cuda && !cpu) mask = ggml_cont(g, mask);
		}
		ggml_tensor *q = ggml_permute(g, ggml_reshape_4d(g, cont(O(0).t), D, H, T, B), 0, 2, 1, 3);   /* [D, T, H, B]: flash attention reads q through its strides */
		ggml_tensor *o = ggml_flash_attn_ext(g, as_dt(q, SK_FLOAT32), kf, vf, fa_mask(mask, q), (float)attr_f(s, "scale", 1.0 / std::sqrt((double)D)), 0.0f, (float)attr_f(s, "softcap", 0.0));
		ggml_flash_attn_ext_set_prec(o, GGML_PREC_F32);
		if (attr_i(s, "sinks", 0)) ggml_flash_attn_ext_add_sinks(o, f32(cont(O(s.noperands - 1).t)));
		/* o: [D, H, T, B], the layout of [B, T, H * D] */
		res[i] = { { as_dt(ggml_reshape_4d(g, o, D * H, T, B, 1), dt), dt }, { kc, st(3).dtype }, { vc, st(4).dtype } };
		for (InSpec &is : pl->ins) if (is.step == s.operands[3] || is.step == s.operands[4]) is.alias_target = true;
		return true;
	}
	case SKOP_SET_ROWS: {   /* rows [B, ...] at rows idx of the pool [S, ...] (an input, written in place: its result is a view of the bound memory) */
		const sk_step &ps = st(0);
		if (gdn_in_place.count((int32_t)i)) {   /* (the rows' states were advanced in the pool: gdn_slots_own) the pool, after the rule */
			ggml_tensor *pool = O(0).t;
			v[i] = { ggml_reshape_4d(g, pool, pool->ne[0], pool->ne[1], pool->ne[2], pool->ne[3]), ps.dtype };
			if (pool_heads_t.count((int32_t)i)) heads_t.insert(v[i].t);
			for (InSpec &is : pl->ins) if (is.step == s.operands[0]) is.alias_target = true;
			return true;
		}
		ggml_tensor *pool = O(0).t, *ix = cont(O(1).t);
		int64_t S = ps.dims[0], R = ggml_nelements(pool) / S, B = st(2).dims[0];
		ggml_tensor *a = ggml_reshape_2d(g, pool, R, S), *rows = ggml_reshape_2d(g, cont(O(2).t), R, B);
		if (host_readable(p, s.operands[1])) {   /* (round 85) indices read on the host (a Generator's slots): checked there before each run, one Int32
			                                       * copy for every set_rows of them (each guarded on the device was 6 kernels: 36 a step of a slot decode) */
			ggml_tensor *&m = setrows_ix[s.operands[1]];
			if (!m) { m = ix->type == GGML_TYPE_I32 ? ix : ggml_cast(g, ix, GGML_TYPE_I32); pl->set_rows_checks.push_back({ s.operands[1], S }); }
			ix = m;
		} else
		ix = ggml_cast(g, guard(f32(ix), 0.0, (double)(S - 1), "set_rows(): a row index computed in the graph is not a row of the pool (0 .. " + std::to_string(S - 1) + ")"), GGML_TYPE_I32);
		ggml_tensor *r = runs(ggml_set_rows(g, a, (rows->type == GGML_TYPE_F16 && a->type == GGML_TYPE_F16) || rows->type == GGML_TYPE_F32 ? rows : f32(rows), ix));
		if (!r) r = runs(ggml_set_rows(g, a, f32(rows), ix));
		if (!r) return no("set_rows: ggml's SET_ROWS does not run these types here");
		v[i] = { ggml_reshape_4d(g, r, pool->ne[0], pool->ne[1], pool->ne[2], pool->ne[3]), ps.dtype };
		if (pool_heads_t.count((int32_t)i)) heads_t.insert(v[i].t);   /* (the states in ggml's order: so is the pool it writes) */
		for (InSpec &is : pl->ins) if (is.step == s.operands[0]) is.alias_target = true;
		return true;
	}
	case SKOP_GATED_DELTA_RULE: {
		const sk_step &qs = st(0), &vs = st(2);
		int64_t B = qs.dims[0], T = qs.dims[1], Hk = qs.dims[2], dk = qs.dims[3], Hv = vs.dims[2], dv = vs.dims[3];
		bool l2 = attr_i(s, "l2", 1) != 0;
		double scale = attr_f(s, "scale", 1.0 / std::sqrt((double)dk));
		/* the decomposition's x * rsqrt(sum(x^2) + 1e-6), times f, exactly: rms_norm(x, 1e-6 / dk) / sqrt(dk) (x / sqrt(mean(x^2) + eps)), one kernel
		 * and a scale (ggml-cuda fuses the two). Not ggml's l2_norm, x / max(|x|, eps): 5e-7 / sum(x^2) relative apart, 7.6e-4 in the logits of
		 * qwen3_5-tiny, whose keys are small (ModelsTest, the slot decoder against the reference) */
		auto norm = [&](ggml_tensor *x, double f) { return ggml_scale(g, ggml_rms_norm(g, x, (float)(1e-6 / (double)dk)), (float)(f / std::sqrt((double)dk))); };
		auto qk = [&](ggml_tensor *x, double f) { return l2 ? norm(x, f) : std::fabs(f - 1.0) > 1e-12 ? ggml_scale(g, x, (float)f) : x; };
		/* (ternary round 10) ggml-cuda's L2_NORM reads rows apart in memory: q and k (views of the convolution's rows) normalised as they are, not
		 * copied first (two copy nodes a layer of the 27B's 8-row step) */
		auto rows_in = [&](ggml_tensor *x) { return l2 && cuda && x->type == GGML_TYPE_F32 && x->nb[0] == 4 ? x : f32(cont(x)); };
		ggml_tensor *q = rows_in(O(0).t), *k = rows_in(O(1).t);   /* [dk, Hk, T, B] */
		const double fix = scale * std::sqrt((double)dv);   /* ggml scales the output by 1 / sqrt(dv) */
		q = qk(q, fix); k = qk(k, 1.0);
		[[maybe_unused]] ggml_tensor *q_hk = q, *k_hk = k;   /* ([dk, Hk, T, B]: gdn_slots_own reads the key heads by index) */
		/* (ternary round 2) key heads tiled over the value heads by the graph (Qwen3.5's GGUF files: q and k each a concat of n copies of the
		 * same Hk / n heads along the heads, value head j reading key head j mod (Hk / n)) are ggml's own order: ggml gets the Hk / n heads.
		 * Its chunked tensor-core path (gated-delta-net-mma.cu) takes only 16 key heads, so the repeated 48 sent the 27B's prefill to the
		 * per-token kernel (28 ms of 362 in a prefill of 512 tokens; llama.cpp 17) */
		ggml_tensor *q_t = nullptr, *k_t = nullptr;
		if (Hv == Hk) {
			auto tiled = [&](int32_t op) -> int32_t {   /* the step repeated, or -1 */
				const sk_step &c = p->steps[op];
				if (c.kind != SK_STEP_OP || c.op != SKOP_CONCAT || c.ndim != 4 || c.iv[0] != 2 || c.noperands < 2) return -1;
				for (uint32_t j = 1; j < c.noperands; j++) if (c.operands[j] != c.operands[0]) return -1;
				return c.operands[0];
			};
			const int32_t tq = tiled(s.operands[0]), tk = tiled(s.operands[1]);
			if (tq >= 0 && tk >= 0 && p->steps[tq].dims[2] == p->steps[tk].dims[2] && v[tq].t && v[tk].t) {
				q_t = rows_in(v[tq].t); k_t = rows_in(v[tk].t);   /* (ternary round 10: as they are, as q and k above) */
				q_t = qk(q_t, fix); k_t = qk(k_t, 1.0);
			}
		}
		if (Hv != Hk) {   /* our heads are grouped (key head h / (Hv / Hk)); ggml's would be tiled: repeat each key head in place */
			int64_t rep = Hv / Hk;
			ggml_tensor *tq = ggml_new_tensor_4d(g, GGML_TYPE_F32, dk, rep, Hk, T * B);
			q = ggml_reshape_4d(g, ggml_repeat(g, ggml_reshape_4d(g, q, dk, 1, Hk, T * B), tq), dk, Hv, T, B);
			k = ggml_reshape_4d(g, ggml_repeat(g, ggml_reshape_4d(g, k, dk, 1, Hk, T * B), tq), dk, Hv, T, B);
		}
		ggml_tensor *vv = f32(cont(O(2).t));
		ggml_tensor *gg = ggml_reshape_4d(g, f32(cont(O(3).t)), 1, Hv, T, B), *bb = ggml_reshape_4d(g, f32(cont(O(4).t)), 1, Hv, T, B);
		/* the state: ours [B, Hv, dk, dv] (dv fastest), ggml's per head transposed (dk fastest). A state that is an input of the program, read
		 * by nothing else, Float32: its memory holds ggml's order (LAYOUT_HEADS_T, the tensors keep the tag; their meaning is unchanged: the
		 * plugin turns them around where they leave its plans), else transposed in and out here */
		const sk_step &ss = st(5);
		InSpec *sin = nullptr;
		bool out_direct = false;   /* the new state is a result of the program as it is (its RESULT step read by nothing else) */
		for (uint32_t j = i + 1; j < p->nsteps && !out_direct; j++) {
			const sk_step &rs = p->steps[j];
			if (rs.kind != SK_STEP_OP || rs.op != SKOP_RESULT || rs.operands[0] != (int32_t)i || rs.iv[0] != 1 || uses[j] != 1) continue;
			for (uint32_t k = 0; k < p->noutputs; k++) if (p->outputs[k] == (int32_t)j) out_direct = true;
		}
		/* (round 98) or read by several gated delta rules of which one gives the new state as a result and the others' new states are read by nothing
		 * (a speculative round: the rule over the drafts for its outputs, and again with the rejected tokens' updates off for the state): each
		 * reads the input's memory in ggml's order, no transposes (3 of about 3 MB a layer and round on the 27B) */
		auto shared_state = [&](int32_t k5) {
			int direct = 0;
			for (uint32_t r = 0; r < p->nsteps; r++) {
				const sk_step &rd = p->steps[r];
				bool reads = false;
				for (uint32_t j = 0; j < rd.noperands; j++) if (rd.operands[j] == k5) { if (j != 5) return false; reads = true; }
				if (!reads) continue;
				if (rd.kind != SK_STEP_OP || rd.op != SKOP_GATED_DELTA_RULE) return false;
				bool is_direct = false, read = false;
				for (uint32_t j = r + 1; j < p->nsteps; j++) {
					const sk_step &rs = p->steps[j];
					if (rs.kind != SK_STEP_OP || rs.op != SKOP_RESULT || rs.operands[0] != (int32_t)r || rs.iv[0] != 1) continue;
					bool out = false;
					for (uint32_t k = 0; k < p->noutputs; k++) if (p->outputs[k] == (int32_t)j) out = true;
					if (out && uses[j] == 1) is_direct = true;
					else if (uses[j] > 0) read = true;
				}
				if (read) return false;
				if (is_direct) direct++;
			}
			return direct == 1;
		};
		if (ss.kind == SK_STEP_INPUT && ss.dtype == SK_FLOAT32 && dk == dv && ((out_direct && uses[s.operands[5]] == 1) || (!check && shared_state(s.operands[5]))))
			for (InSpec &is : pl->ins) if (is.step == s.operands[5] && !is.alias_target) sin = &is;
		/* a slot pool of states: the state take(pool, slots) (or where(c, x, it), c per row, x a scalar), the new state written back only by
		 * set_rows(pool, slots, it), a result of the program; the pool's memory then holds ggml's order (no transposes in and out at every step) */
		bool pooled = false;   /* (the new state goes only into set_rows: read where ggml made it, no copy of its own) */
		[[maybe_unused]] int32_t pool_tk = -1, pool_set_rows = -1;   /* (pooled: the take of the pool, the set_rows that writes it back) */
		if (!sin && dk == dv && !check) {
			int32_t k5 = s.operands[5], tk = k5;
			const sk_step &w5 = p->steps[k5];
			auto ones = [&](const sk_step &x, int from) { for (int d = from; d < x.ndim; d++) if (x.dims[d] != 1) return false; return true; };
			/* (compiler 4) a where only as slot_reset made it (the take itself, the starting rows zeroed before the run): the slot kernel reads the pool
			 * as it is, so any other where would be left out */
			if (w5.kind == SK_STEP_OP && w5.op == SKOP_WHERE && uses[k5] == 1 && ones(p->steps[w5.operands[0]], 1) && ones(p->steps[w5.operands[1]], 0) && v[k5].t && v[k5].t == v[w5.operands[2]].t) tk = w5.operands[2];
			const sk_step &t = p->steps[tk];
			int32_t pool = t.kind == SK_STEP_OP && t.op == SKOP_TAKE && t.iv[0] == 0 && uses[tk] == 1 ? t.operands[0] : -1;
			if (pool >= 0 && p->steps[pool].kind == SK_STEP_INPUT && (p->steps[pool].dtype == SK_FLOAT32 || p->steps[pool].dtype == SK_FLOAT16) && uses[pool] == 2) {
				int32_t sr = -1;
				for (uint32_t j = i + 1; j < p->nsteps && sr < 0; j++) {
					const sk_step &rs = p->steps[j];
					if (rs.kind != SK_STEP_OP || rs.op != SKOP_RESULT || rs.operands[0] != (int32_t)i || rs.iv[0] != 1 || uses[j] != 1) continue;
					for (uint32_t q = j + 1; q < p->nsteps && sr < 0; q++) {
						const sk_step &w = p->steps[q];
						if (w.kind != SK_STEP_OP || w.op != SKOP_SET_ROWS || w.operands[0] != pool || w.operands[1] != t.operands[1] || w.operands[2] != (int32_t)j || uses[q] != 1) continue;
						for (uint32_t o = 0; o < p->noutputs; o++) if (p->outputs[o] == (int32_t)q) sr = (int32_t)q;
					}
				}
				if (sr >= 0) for (InSpec &is : pl->ins) if (is.step == pool) { is.layout = LAYOUT_HEADS_T; pool_heads_t.insert(sr); sin = &is; pooled = true; pool_tk = tk; pool_set_rows = sr; }
			}
		}
		if (sin) sin->layout = LAYOUT_HEADS_T;
#ifdef SKEIN_GGML_CUDA_KERNELS
		const bool varlen = s.noperands == 7;   /* (compiler 4, item 1+4) a flat token batch: only this lowering (the claim checked its form); the option gdn_slots does not apply */
		if (pooled && (B > 1 || st(5).dtype == SK_FLOAT16 || varlen) && cuda && (pl->gdn_slots || varlen) && pool_tk >= 0 && (dk == 16 || dk == 32 || dk == 64 || dk == 128)) {
			/* (round 85) several rows of a slot pool (round 93: or one of a Float16 pool, which ggml's path would cast in and out): the rows' states advanced where they sit (gdn_slots_own), no gather and no write-back
			 * (round 84: 1.5 ms each of a 32-row step of Qwen3.5-0.8B). The set_rows that wrote the new states back is then the pool itself */
			const sk_step &tks = p->steps[pool_tk];
			ggml_tensor *pool_t = v[tks.operands[0]].t, *ixs = v[tks.operands[1]].t;
			if (pool_t && ixs && (pool_t->type == GGML_TYPE_F32 || pool_t->type == GGML_TYPE_F16) && ggml_is_contiguous(pool_t) && !pool_t->view_src) {
				ggml_tensor *ix = ixs->type == GGML_TYPE_I32 ? cont(ixs) : ggml_cast(g, ixs, GGML_TYPE_I32);
				/* (ternary round 3) key heads tiled by the graph: the untiled ones, each value head reading key head h mod Hk */
				/* (ternary round 10) v as it is where its heads are contiguous (the kernel takes its tokens' and rows' strides): a view of the
				 * convolution's rows was copied first, a copy node a layer of the 27B's 8-row step */
				ggml_tensor *vr = O(2).t;
				if (vr->type == GGML_TYPE_F32 && vr->nb[0] == 4 && vr->nb[1] == (size_t)dv * 4 && vr->nb[2] % 4 == 0 && vr->nb[3] % 4 == 0) vv = vr;
				ggml_tensor *args[8] = { cont(q_t ? q_t : q_hk), cont(k_t ? k_t : k_hk), vv, cont(gg), cont(bb), pool_t, ix, varlen ? ggml_cast(g, O(6).t, GGML_TYPE_I32) : nullptr };
				ggml_tensor *o = ggml_custom_4d(g, GGML_TYPE_F32, dv, Hv, T, B, args, varlen ? 8 : 7, own_op_cpu, 1, q_t ? &gdn_slots_own_tiled : &gdn_slots_own);
				pl->own_ops = true;
				pl->slot_checks.push_back({ tks.operands[1], p->steps[tks.operands[0]].dims[0] });
				gdn_in_place.insert(pool_set_rows);
				res[i] = { { o, SK_FLOAT32 }, { o, ss.dtype } };   /* (the new state: nothing reads it but the set_rows, which is the pool) */
				return true;
			}
		}
		/* (compiler 4) asked whether it translates (check mode: the pool's form above is looked for only when the plan is made): the claim checked
		 * the form, so the results' shapes. This was never asked before the claim held on ggml-cuda (the program had every device) */
		if (varlen && check) { ggml_tensor *o = ggml_new_tensor_4d(g, GGML_TYPE_F32, dv, Hv, T, B); res[i] = { { o, SK_FLOAT32 }, { O(5).t, ss.dtype } }; return true; }
#endif
		if (s.noperands == 7) return no("gated_delta_rule over a flat token batch: not in the form the slot kernel takes");
		const int st_dt = ss.dtype == SK_FLOAT16 ? SK_FLOAT16 : SK_FLOAT32;
		ggml_tensor *s0 = sin ? f32(cont(O(5).t)) : copy(ggml_transpose(g, ggml_reshape_4d(g, f32(cont(O(5).t)), dv, dk, Hv, B)));
		ggml_tensor *r = q_t ? runs(ggml_gated_delta_net(g, q_t, k_t, vv, gg, bb, s0, 1)) : nullptr;
		if (!r) r = runs(ggml_gated_delta_net(g, q, k, vv, gg, bb, s0, 1));
		if (!r) return no("gated_delta_rule: ggml's GATED_DELTA_NET does not run these shapes here");
		ggml_tensor *o = ggml_view_4d(g, r, dv, Hv, T, B, dv * 4, dv * Hv * 4, dv * Hv * T * 4, 0);
		ggml_tensor *sn = ggml_view_4d(g, r, dk, dv, Hv, B, dk * 4, dk * dv * 4, dk * dv * Hv * 4, (size_t)dv * Hv * T * B * 4);
		ggml_tensor *sout = pooled ? sn : sin ? ggml_cont(g, sn) : copy(ggml_transpose(g, sn));   /* (back to dv fastest) */
		if (sin) heads_t.insert(sout);
		res[i] = { { ggml_is_contiguous(o) ? o : ggml_cont(g, o), SK_FLOAT32 }, { as_dt(sout, st_dt), st_dt } };   /* (the output: a view of the first part; round 93: a Float16
		                                                                                                                 * state's new value rounded to Float16) */
		return true;
	}
	case SKOP_MATMUL_NBITS: {
		const sk_step &x = st(0);
		int64_t N = attr_i(s, "N", 0), K = attr_i(s, "K", 0), nb = K / 32;
		const uint8_t *qb = param_bytes(p, s.operands[1]), *sb = param_bytes(p, s.operands[2]), *zb = s.noperands > 3 ? param_bytes(p, s.operands[3]) : nullptr;
		if (!check && (!qb || !sb || (s.noperands > 3 && !zb))) return no("matmul_nbits: the weights are not in host memory");
		const int sdt = st(2).dtype;
		if (sdt != SK_FLOAT16 && sdt != SK_FLOAT32) return no("matmul_nbits: scales of dtype %d", sdt);
		/* (issue #12) blocks of 64, 128 ... weights (compressed-tensors, GPTQ): the scales and zero points repeated to blocks of 32. The keys of the weights stay those of the
		 * file's pointers (and the block size): a weight shared by plans is found by them */
		const int64_t blk = attr_i(s, "block_size", 32);
		const uint8_t *sb_file = sb, *zb_file = zb;
		Blocks32 b32;
		if (blk != 32 && !check) { b32 = blocks32(sb, zb, N, K, blk, sdt); sb = b32.s->data(); zb = zb ? b32.z->data() : nullptr; }
		/* numerics 'mixed' with the activation quantised to Q8_1 (cast(cast(x, Q8_1), dtype): what skein-std's models write under 'mixed' and
		 * 'auto'): ggml's integer product of the activation's source and the weight's blocks below, under the contract of 'mixed' (llama.cpp's
		 * products: the Q5_0/Q4_0 offset is taken with the float sum of the activation) */
		const sk_step &xs = p->steps[s.operands[0]];
		const bool aq = !float_qmm && sdt == SK_FLOAT16 && p->numerics == SK_NUMERICS_MIXED && xs.kind == SK_STEP_OP && xs.op == SKOP_CAST
			&& p->steps[xs.operands[0]].kind == SK_STEP_OP && p->steps[xs.operands[0]].op == SKOP_CAST && p->steps[xs.operands[0]].dtype == SK_Q8_1;
#ifdef SKEIN_GGML_CUDA_KERNELS
		/* (round 91) ggml-cuda: the plugin's own product (awq.cu: docs/design/quant-matvec.md), of the AWQ weight's own 4-bit values repacked into its device
		 * copy (4.625 bits a weight; the Q4_1 of 'mixed' was 5, the Q5_0 5.5): q - z exact, each group's sum in Float32 times s. The activation as it is
		 * for the mat-vec (Float32), rounded to Float16 (scaled per row and slice by a power of two) for the tensor cores: where the matmul precision
		 * allows that ('mixed', or below 'highest'); at 'highest' only up to 4 rows, all by the mat-vec. Under 'mixed' the Q8_1 cast's source. */
		if (cuda && pl->awq_kernel && sdt == SK_FLOAT16 && K % 32 == 0 && N > 0 && q4k_mma_dev()) {
			const int64_t rows = ggml_nelements(O(0).t) / K;
			const bool highest = !aq && sk_step_precision(p, &s) >= SK_PRECISION_HIGHEST;
			if (auto jt = nbjoin_of.find(i); jt != nbjoin_of.end()) {   /* (ternary round 8) one of joined products: its rows of the one product */
				NbJoin &J = nbjoins[jt->second];
				if (!J.r) {
					struct Part { const uint8_t *q, *s, *z; int64_t N; };
					std::vector<Part> parts;
					std::string key = "awqj";
					for (uint32_t st : J.steps) {
						const sk_step &u = p->steps[st];
						Part pt{ check ? nullptr : param_bytes(p, u.operands[1]), check ? nullptr : param_bytes(p, u.operands[2]),
						         check || u.noperands < 4 ? nullptr : param_bytes(p, u.operands[3]), attr_i(u, "N", 0) };
						if (!check && (!pt.q || !pt.s || (u.noperands > 3 && !pt.z))) return no("matmul_nbits: a joined product's weights are not in host memory");
						char b[64]; snprintf(b, sizeof b, ":%p:%p:%p", (const void *)pt.q, (const void *)pt.s, (const void *)pt.z); key += b;
						parts.push_back(pt);
					}
					const int64_t JN = J.N, Np = skein_awq_rows(K, JN);
					HostFill wf;
					if (!check) wf = [K, JN, Np, parts](uint8_t *d) {
						int64_t off = 0;
						for (const Part &pt : parts) {
							par_for(pt.N, 1, [&](int64_t lo, int64_t hi) { skein_awq_repack_part(pt.q, (const uint16_t *)pt.s, pt.z, d, K, JN, off, lo, hi); }, K);
							off += pt.N;
						}
						skein_awq_repack(nullptr, nullptr, nullptr, d, K, JN, JN, Np);   /* (the padded rows: zero) */
					};
					int64_t wne[4] = { (int64_t)skein_awq_bytes(K, JN), 1, 1, 1 };
					ggml_tensor *wt = host_weight(GGML_TYPE_I8, wne, std::move(wf), key);
					ggml_tensor *xa = cont(f32(aq ? v[p->steps[xs.operands[0]].operands[0]].t : O(0).t));
					xa = ggml_reshape_2d(g, xa, K, ggml_nelements(xa) / K);
					ggml_tensor *args[2] = { xa, wt };
					pl->own_ops = true;
					const int mvr = highest ? 4 : std::min(4, pl->awq_mv_rows);
					J.r = ggml_custom_4d(g, GGML_TYPE_F32, JN, xa->ne[1], 1, 1, args, 2, own_op_cpu, 1, &awq_own[p->deterministic > 0 ? 1 : 0][mvr][aq ? 1 : 0]);
				}
				size_t m = 0;
				while (J.steps[m] != i) m++;
				int64_t ne[4];
				if (!ne_of(s, ne)) return false;
				ggml_tensor *view = ggml_view_2d(g, J.r, N, J.r->ne[1], J.r->nb[1], (size_t)J.off[m] * sizeof(float));
				v[i] = { as_dt(shaped(view, ne), x.dtype), x.dtype };
				return true;
			}
			if (!highest || rows <= 4) {
				const int mvr = highest ? 4 : std::min(4, pl->awq_mv_rows);
				const int64_t Np = skein_awq_rows(K, N);
				HostFill wf;
				if (!check) wf = [K, N, Np, qb, sb, zb, b32](uint8_t *d) { par_for(Np, 1, [&](int64_t lo, int64_t hi) { skein_awq_repack(qb, (const uint16_t *)sb, zb, d, K, N, lo, hi); }, K); };
				int64_t wne[4] = { (int64_t)skein_awq_bytes(K, N), 1, 1, 1 };
				char key[112]; snprintf(key, sizeof key, "awq:%p:%p:%p:%lld", (const void *)qb, (const void *)sb_file, (const void *)zb_file, (long long)blk);
				ggml_tensor *wt = host_weight(GGML_TYPE_I8, wne, std::move(wf), key);
				ggml_tensor *xa = cont(f32(aq ? v[p->steps[xs.operands[0]].operands[0]].t : O(0).t));
				xa = ggml_reshape_2d(g, xa, K, ggml_nelements(xa) / K);
				ggml_tensor *args[2] = { xa, wt };
				pl->own_ops = true;
				ggml_tensor *y = ggml_custom_4d(g, GGML_TYPE_F32, N, xa->ne[1], 1, 1, args, 2, own_op_cpu, 1, &awq_own[p->deterministic > 0 ? 1 : 0][mvr][aq ? 1 : 0]);
				int64_t ne[4];
				if (!ne_of(s, ne)) return false;
				v[i] = { as_dt(shaped(y, ne), x.dtype), x.dtype };
				return true;
			}
		}
#endif
		if ((!float_qmm && !aq) || sdt != SK_FLOAT16) {   /* (q - z) s in Float32 (the decomposition's weight, exactly) as a dense Float32 weight: ggml-cuda and ggml-cpu quantise the activation of a Q4_0 product, and Q4_0's scale is Float16 */
			HostFill wf;
			if (!check) wf = [N, K, nb, qb, sb, zb, sdt, b32](uint8_t *d) { par_for(N * K, K, [&](int64_t lo, int64_t hi) { for (int64_t n = lo / K; n < hi / K; n++) for (int64_t kk = 0; kk < K; kk++) {
				int64_t e = n * K + kk, idx = n * nb + kk / 32;
				int q = (qb[e / 2] >> (4 * (e & 1))) & 15, z = zb ? (zb[idx / 2] >> (4 * (idx & 1))) & 15 : 8;
				float sc;
				if (sdt == SK_FLOAT32) memcpy(&sc, sb + idx * 4, 4);
				else { uint16_t h; memcpy(&h, sb + idx * 2, 2); uint32_t sign = (h >> 15) & 1, ex = (h >> 10) & 31, m = h & 1023; double v2 = ex == 0 ? std::ldexp((double)m, -24) : ex == 31 ? (m ? NAN : INFINITY) : std::ldexp((double)(m | 1024), (int)ex - 25); sc = (float)(sign ? -v2 : v2); }
				float w = (float)(q - z) * sc;
				memcpy(d + e * 4, &w, 4);
			} }); };
			int64_t wne[4] = { K, N, 1, 1 }, ne[4];
			ggml_tensor *xa = f32(cont(O(0).t));
			char key[112]; snprintf(key, sizeof key, "nbd:%p:%p:%p:%lld", (const void *)qb, (const void *)sb_file, (const void *)zb_file, (long long)blk);
			ggml_tensor *y = ggml_mul_mat(g, host_weight(GGML_TYPE_F32, wne, std::move(wf), key), ggml_reshape_2d(g, xa, K, ggml_nelements(xa) / K));
			ggml_mul_mat_set_prec(y, GGML_PREC_F32);
			if (!ne_of(s, ne)) return false;
			v[i] = { as_dt(shaped(y, ne), x.dtype), x.dtype };
			return true;
		}
		/* the exact weights (q - z) s as a ggml block type: with zero points q - z + 16 in [1, 31] is Q5_0 (d = s, 5-bit values minus 16), without
		 * them q - 8 is Q4_0; 22 or 18 bytes per 32 weights, one product. aq with zero points: Q4_1 as libskein's loader converts these weights
		 * (d = s, m = -z s rounded to Float16: the weight within that rounding; 20 bytes), the type ggml's integer products read fastest */
		const ggml_type wtype = !zb ? GGML_TYPE_Q4_0 : aq ? GGML_TYPE_Q4_1 : GGML_TYPE_Q5_0;
		const size_t bb = ggml_type_size(wtype);
		int64_t wne[4] = { K, N, 1, 1 };
		char wkey_[112]; snprintf(wkey_, sizeof wkey_, "nb:%p:%p:%p:%lld", (const void *)qb, (const void *)sb_file, (const void *)zb_file, (long long)blk);
		HostFill wbytes;
		if (!check && !have_weight(wtype, wne, wkey_)) wbytes = [N, K, nb, bb, wtype, qb, sb, zb, b32](uint8_t *d) { par_for(N * nb * 32, nb * 32, [&](int64_t lo, int64_t hi) { for (int64_t n = lo / (nb * 32); n < hi / (nb * 32); n++) for (int64_t b = 0; b < nb; b++) {
			int64_t idx = n * nb + b;
			uint8_t *blk = d + (size_t)idx * bb;
			memcpy(blk, sb + idx * 2, 2);   /* d = s (Float16) */
			const uint8_t *src = qb + (size_t)n * (K / 2) + (size_t)b * 16;   /* AWQ UInt4: element 2j in the low nibble of byte j */
			int z = zb ? (zb[idx / 2] >> (4 * (idx & 1))) & 15 : 8;
			uint8_t e[32];
			for (int j = 0; j < 16; j++) { e[2 * j] = src[j] & 15; e[2 * j + 1] = src[j] >> 4; }
			if (wtype == GGML_TYPE_Q5_0) {
				uint32_t qh = 0;
				for (int j = 0; j < 32; j++) { e[j] = (uint8_t)(e[j] - z + 16); qh |= (uint32_t)(e[j] >> 4 & 1) << j; }
				memcpy(blk + 2, &qh, 4);
				for (int j = 0; j < 16; j++) blk[6 + j] = (uint8_t)((e[j] & 15) | (e[j + 16] & 15) << 4);   /* element j low, j + 16 high */
			} else if (wtype == GGML_TYPE_Q4_1) {
				uint16_t h; memcpy(&h, sb + idx * 2, 2);
				ggml_fp16_t m = ggml_fp32_to_fp16(-(float)z * ggml_fp16_to_fp32(h));   /* (-z s is exact in Float32; rounded once, to nearest even) */
				memcpy(blk + 2, &m, 2);
				for (int j = 0; j < 16; j++) blk[4 + j] = (uint8_t)(e[j] | e[j + 16] << 4);
			} else for (int j = 0; j < 16; j++) blk[2 + j] = (uint8_t)(e[j] | e[j + 16] << 4);
		} }); };
		ggml_tensor *wq = host_weight(wtype, wne, std::move(wbytes), wkey_);
		/* aq: up to 8 rows ggml's MMVQ quantises the source itself (no quantise/dequantise pair); more rows: the dequantised Q8_1 values, which MMQ
		 * quantises to the same q and d. Otherwise a Float16 activation as it is (the product dequantises to Float32 and accumulates in Float32) */
		ggml_tensor *xa = cont(aq && ggml_nelements(O(0).t) / K <= 8 ? v[p->steps[xs.operands[0]].operands[0]].t : O(0).t);
		if ((xa->type != GGML_TYPE_F16 && xa->type != GGML_TYPE_F32) || metal || aq) xa = f32(xa);
		ggml_tensor *y = ggml_mul_mat(g, wq, ggml_reshape_2d(g, xa, K, ggml_nelements(xa) / K));
		ggml_mul_mat_set_prec(y, GGML_PREC_F32);
		if (xa->type != GGML_TYPE_F32 && !runs(y)) { y = ggml_mul_mat(g, wq, ggml_reshape_2d(g, f32(xa), K, ggml_nelements(xa) / K)); ggml_mul_mat_set_prec(y, GGML_PREC_F32); }
		int64_t ne[4];
		if (!ne_of(s, ne)) return false;
		v[i] = { as_dt(shaped(y, ne), x.dtype), x.dtype };
		return true;
	}
	}
	return no("%s", s.op_name);
}

/* the program with the leading dimensions of 1 of its values of more than 4 dimensions dropped (ggml has 4; a decomposition's batch of one, attention's
 * [B, Hk, G, T, D] with B = 1): the steps' dimensions and the axes of their encodings renumbered. Values that are not so stay as they are (the
 * translation then names them). The arrays live in store. */
struct Squeezed {
	sk_program p;
	std::vector<sk_step> steps;
	std::deque<std::vector<int64_t>> store;
};

void squeeze(const sk_program *src, Squeezed &q)
{
	q.p = *src;
	q.steps.assign(src->steps, src->steps + src->nsteps);
	std::vector<int> drop(src->nsteps, 0);
	for (uint32_t i = 0; i < src->nsteps; i++) {
		const sk_step &s = src->steps[i];
		if (s.ndim <= 4) continue;
		int k = s.ndim - 4;
		bool ok = true;
		for (int a = 0; a < k; a++) if (s.dims[a] != 1) ok = false;
		if (ok) drop[i] = k;
	}
	auto vec = [&](std::vector<int64_t> v) -> const int64_t * { q.store.push_back(std::move(v)); return q.store.back().data(); };
	/* a step that cannot be squeezed is left as it is, and so are its operands (it reads their dimensions as its own rank's: round 56, a
	 * permute of 7 axes read 4 of a squeezed operand and 3 past them): again from the start until none fails */
	for (bool again = true; again;) {
	again = false;
	q.steps.assign(src->steps, src->steps + src->nsteps);
	for (uint32_t i = 0; i < src->nsteps; i++) {
		sk_step &s = q.steps[i];
		int k = drop[i], kin = s.noperands && s.operands[0] >= 0 ? drop[s.operands[0]] : 0;
		bool shaped_ = s.kind == SK_STEP_OP && !SKOP_IS_NAMED(s.op) && s.op != SKOP_RESULT && s.op != SKOP_EXTERNAL;
		if (k) { s.dims += k; s.ndim -= k; if (s.dim_names) s.dim_names += k; }
		if (!shaped_ || (!k && !kin)) continue;
		std::vector<int64_t> iv(s.iv, s.iv + s.niv);
		bool ok = true;
		switch (s.op) {
		case SKOP_RESHAPE: case SKOP_BROADCAST_TO: if (k) iv.erase(iv.begin(), iv.begin() + k); break;
		case SKOP_FULL: if (k) iv.erase(iv.begin(), iv.begin() + k); break;
		case SKOP_PERMUTE_DIMS: {
			if (k != kin) { ok = false; break; }
			std::vector<int64_t> n;
			for (int a = 0; a < (int)iv.size(); a++) { if (a < k) { if (iv[a] != a) ok = false; } else n.push_back(iv[a] - k); }
			iv = n;
			break;
		}
		/* (slice, pad: only the axes dropped from the operand too; a result's axis of 1 cut from a longer one, or padded from none, is the operation's) */
		case SKOP_SLICE: { if (k != kin) { ok = false; break; } size_t c = std::min(iv.size(), (size_t)4 * k); iv.erase(iv.begin(), iv.begin() + c); break; }
		case SKOP_PAD: if (k != kin) { ok = false; break; } iv.erase(iv.begin(), iv.begin() + 2 * k); break;
		case SKOP_UPDATE_SLICE: iv.erase(iv.begin(), iv.begin() + 2 * kin); break;
		case SKOP_FLIP: { std::vector<int64_t> n; for (int64_t a : iv) if (a >= k) n.push_back(a - k); iv = n; break; }
		case SKOP_SUM: case SKOP_MAX: case SKOP_PROD: {
			std::vector<int64_t> n{ iv[0], iv[1] };
			for (size_t j = 2; j < iv.size(); j++) if (iv[j] >= kin) n.push_back(iv[j] - kin);
			iv = n;
			break;
		}
		case SKOP_TAKE: case SKOP_SCATTER_ADD: case SKOP_CONCAT: if (iv[0] < kin) ok = false; else iv[0] -= kin; break;
		case SKOP_TOPK_VALUES: case SKOP_TOPK_INDICES: if (iv[1] < kin) ok = false; else iv[1] -= kin; break;
		default: break;   /* elementwise, matmul: numpy's alignment from the last axis */
		}
		if (!ok) {   /* (left as it is, its operands too: an error where it is translated, or the step of more than 4 dimensions) */
			drop[i] = 0;
			for (uint32_t j = 0; j < s.noperands; j++) if (s.operands[j] >= 0) drop[s.operands[j]] = 0;
			again = true;
			break;
		}
		s.iv = vec(iv);
		s.niv = (uint32_t)iv.size();
	}
	}
	q.p.steps = q.steps.data();
}

/* builds the graph of p into pl (check: only whether it can) */
struct BoundMark {
	std::vector<ggml_tensor *> marked, copies;
	explicit BoundMark(Plan *pl);
	~BoundMark() { for (ggml_tensor *t : marked) t->data = nullptr; for (ggml_tensor *t : copies) t->op = GGML_OP_CONT; }
};
void g_units(void *, const sk_program *p, int32_t *unit_of);   /* (below; step_workspace's walk) */
#ifdef SKEIN_GGML_CUDA_KERNELS
static void fuse_bf16_casts(Plan *pl);
static void fuse_gelu_colsum(Plan *pl);
static void group_casts(Plan *pl);
static void fuse_matmul_adds(Plan *pl);
static void own_view_copies(Plan *pl);
static void own_ropes(Plan *pl);
static void group_adamw(Plan *pl);
#endif
bool translate_impl(Plan *pl, const sk_program *p0, Squeezed &sq, bool check, char *why, size_t whylen)
{
	const auto t_start = std::chrono::steady_clock::now();
	squeeze(p0, sq);
	const sk_program *p = &sq.p;
	Tr tr;
	size_t nt = (size_t)p->nsteps * 24 + 256;
	ggml_init_params wp = { ((size_t)p->nsteps * 2 + 16) * ggml_tensor_overhead(), nullptr, true };
	tr.pl = pl; tr.p = p; tr.check = check;   /* check: tensors without the bytes of the weights made here */
	tr.low16 = sk_program_low_dtype(p0) == SK_FLOAT16;   /* (compiler 4: the lower dtype, libskein's rule) */
	tr.float_qmm = pl->dev >= 0 && devs[pl->dev].float_qmm;
	tr.cpu = pl->dev >= 0 && devs[pl->dev].cpu;
	tr.cuda = pl->dev >= 0 && devs[pl->dev].cuda;
	tr.vulkan = pl->dev >= 0 && devs[pl->dev].vulkan;
	tr.metal = pl->dev >= 0 && devs[pl->dev].metal;
	if (pl->dev >= 0 && !tr.cpu && pl->exact_tanh && !check) {
		Dev &dv = devs[pl->dev];
		{ static std::mutex tm; std::lock_guard<std::mutex> lk(tm); if (dv.tanh_f32 < 0) dv.tanh_f32 = tanh_exact(pl->dev); }
		/* (a probe that could not run: as an approximation; either way below is Float32's tanh) */
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (dv.tanh_f32 != 1) tr.own_tanh = tr.cuda ? 1 : 2;
#else
		if (dv.tanh_f32 != 1) tr.own_tanh = 2;
#endif
	}
	if (pl->dev >= 0 && !product_class(pl->dev, why, whylen)) return false;
	tr.prod_prec = pl->dev >= 0 ? devs[pl->dev].precision : SK_PRECISION_HIGHEST;
	tr.chunk_rows = pl->dev >= 0 ? devs[pl->dev].chunk_rows : 0;
	if (tr.chunk_rows > 0)   /* exact products in parts of chunk_rows rows (mul_mat_rows()): per part a view, a copy, a product and a join, per matrix of the batch */
		for (uint32_t i = 0; i < p->nsteps; i++) {
			const sk_step &s = p->steps[i];
			if (s.kind != SK_STEP_OP || s.ndim < 2) continue;
			uint64_t R, B = 1;
			if (s.op == SKOP_CONV2D && s.ndim == 4) {   /* (its product where no kernel of the plugin's takes it: one matrix of N Ho Wo rows) */
				R = 1;
				for (int d : { 0, 2, 3 }) R *= s.dims[d] > 0 ? (uint64_t)s.dims[d] : 1;
			} else if (s.op == SKOP_MATMUL) {
				R = s.dims[s.ndim - 2] > 0 ? (uint64_t)s.dims[s.ndim - 2] : 1;
				for (uint32_t d = 0; d + 2 < (uint32_t)s.ndim; d++) B *= s.dims[d] > 0 ? (uint64_t)s.dims[d] : 1;
			} else continue;
			nt += (size_t)(B * ((R + tr.chunk_rows - 1) / tr.chunk_rows) * 7 + 16);   /* (archs round 6: 5 and 8 fell one tensor short of a mixture's 1024 matrices at 'highest': ggml aborted in ggml_new_object) */
		}
	if (nt > ((size_t)1 << 26)) {   /* (a batch of products beyond any device's memory: ggml_init() of that would fail, and ggml aborts) */
		if (why && whylen) snprintf(why, whylen, "a graph of more than 2^26 ggml tensors (products of batches larger than a device holds)");
		return false;
	}
	ggml_init_params gp = { nt * ggml_tensor_overhead() + ggml_graph_overhead_custom(nt, false), nullptr, true };
	tr.be = pl->dev >= 0 ? backend_of(pl->dev) : nullptr;
	if (pl->dev >= 0 && !tr.be) { snprintf(why, whylen, "%s did not start (%s)", devs[pl->dev].name.c_str(), devs[pl->dev].start_error.c_str()); return false; }   /* (Tr's checks ask its backend) */
	if (pl->dev >= 0) {   /* the device's products: a Float32 x Float32 matmul at a precision above the device's is not this device's */
		/* an operand that is a narrower value widened (a Float16, BFloat16 or block-quantised tensor cast to Float32, through shape operations) makes a
		 * product of that narrower operand: its own contract (a quantised weight's, a Float16 product's), not the Float32 precision's */
		auto widened = [&](int32_t k) {
			for (int hop = 0; hop < 8 && k >= 0; hop++) {
				const sk_step &x = p0->steps[k];
				if (x.kind != SK_STEP_OP) return false;
				if (x.op == SKOP_CAST) { int src = p0->steps[x.operands[0]].dtype; return src == SK_FLOAT16 || src == SK_BFLOAT16 || SK_DTYPE_IS_QUANT(src); }
				if (x.op != SKOP_RESHAPE && x.op != SKOP_PERMUTE_DIMS && x.op != SKOP_BROADCAST_TO && x.op != SKOP_CONTIGUOUS) return false;
				k = x.operands[0];
			}
			return false;
		};
		for (uint32_t i = 0; i < p0->nsteps; i++) {
			const sk_step &q = p0->steps[i];
			if (q.kind != SK_STEP_OP || q.op != SKOP_MATMUL || p0->steps[q.operands[0]].dtype != SK_FLOAT32 || p0->steps[q.operands[1]].dtype != SK_FLOAT32) continue;
			if (widened(q.operands[0]) || widened(q.operands[1])) continue;
			int want = sk_step_precision(p0, &q);
			const Dev &dv = devs[pl->dev];
			/* 'highest' where the batched products are 'high': three products (mul_mat_exact()); 'high' and 'highest' where they are less but
			 * products of a few rows are Float32: in parts of that many rows (mul_mat_rows()) */
			int have = dv.precision == SK_PRECISION_HIGH || dv.chunk_rows ? SK_PRECISION_HIGHEST : dv.precision;
			if (want > have) {
				if (why && whylen) snprintf(why, whylen, "%s: a Float32 product at matmul precision '%s': this device's Float32 products round their inputs to Float16; run it on another device, or ask for matmul precision 'medium' or lower", dv.name.c_str(), sk_precision_name((sk_precision)want));
				return false;
			}
		}
	}
	pl->gctx = ggml_init(gp);
	pl->wctx = ggml_init(wp);
	pl->ictx = ggml_init(wp);
	pl->lctx = ggml_init(wp);
	tr.g = pl->gctx; tr.w = pl->wctx; tr.in = pl->ictx; tr.lin = pl->lctx;
	tr.v.resize(p->nsteps);
	tr.lazy.resize(p->nsteps);
	tr.uses.assign(p->nsteps, 0);
	for (uint32_t i = 0; i < p->nsteps; i++) for (uint32_t j = 0; j < p->steps[i].noperands; j++) if (p->steps[i].operands[j] >= 0) tr.uses[p->steps[i].operands[j]]++;
	for (uint32_t k = 0; k < p->noutputs; k++) tr.uses[p->outputs[k]]++;
	tr.to_f32.assign(p->nsteps, 0);
	/* (compiler 4) but a widening that a softmax reads (through its scale and mask) whose gradient recomputes y from x: the product rounded to
	 * BFloat16 as autocast's, that value read by the softmax and kept for its backward, as torch.compile keeps the scores (Float32 sums were
	 * twice the bytes held to the backward: the chess model's looks layer, 4.6 GB at 12 heads); and the widening that is that gradient's dy */
	std::vector<char> saved16(p->nsteps, 0);
	auto elems = [&](int32_t k) -> int64_t {   /* (-1: not known) */
		const sk_step &e = p->steps[k];
		if (e.ndim < 0 || !e.dims) return -1;
		int64_t n = 1;
		for (int32_t d = 0; d < e.ndim; d++) { if (e.dims[d] < 0) return -1; n *= e.dims[d]; }
		return n;
	};
	for (uint32_t j = 0; j < p->nsteps; j++) {
		const sk_step &u = p->steps[j];
		if (u.kind != SK_STEP_OP || u.op != SKOP_SOFTMAX_GRAD || u.noperands != 2 || u.operands[1] < 0 || !attr_i(u, "of_output", 0)) continue;
		const sk_step &sm = p->steps[u.operands[1]];
		if (sm.kind != SK_STEP_OP || sm.op != SKOP_SOFTMAX || sm.noperands < 1 || sm.operands[0] < 0) continue;
		int32_t k = sm.operands[0];
		const int64_t n = elems(k);
		if (n <= 0) continue;
		for (int op : { SKOP_ADD, SKOP_MUL }) {   /* (the mask, then the scale: the operand of the softmax's size) */
			const sk_step &a = p->steps[k];
			if (a.kind != SK_STEP_OP || a.op != op || a.noperands != 2) continue;
			for (int q = 0; q < 2; q++) if (a.operands[q] >= 0 && elems(a.operands[q]) == n && a.operands[1 - q] >= 0 && elems(a.operands[1 - q]) > 0 && elems(a.operands[1 - q]) < n) { k = a.operands[q]; break; }
		}
		if (p->steps[k].kind == SK_STEP_OP && p->steps[k].op == SKOP_CAST) saved16[k] = 1;
		/* (and its dy, the gradient's product (dO V^T): BFloat16 as autocast's bmm writes it, read so by the gradient's kernel) */
		if (u.operands[0] >= 0 && p->steps[u.operands[0]].kind == SK_STEP_OP && p->steps[u.operands[0]].op == SKOP_CAST) saved16[u.operands[0]] = 1;
	}
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step &st = p->steps[i];
		if (saved16[i]) {
			if (st.dtype == SK_FLOAT32 && st.noperands == 1 && st.operands[0] >= 0 && tr.uses[st.operands[0]] == 1) pl->scores_bf16++;
			continue;
		}
		if (st.kind == SK_STEP_OP && st.op == SKOP_CAST && st.dtype == SK_FLOAT32 && st.noperands == 1 && st.operands[0] >= 0 && tr.uses[st.operands[0]] == 1) {
			/* (compiler 4) through the views read only on the way (a weight gradient's product transposed to the weight's layout, then cast) */
			int32_t k = st.operands[0];
			tr.to_f32[k] = 1;
			while (p->steps[k].kind == SK_STEP_OP && (p->steps[k].op == SKOP_PERMUTE_DIMS || p->steps[k].op == SKOP_RESHAPE) && p->steps[k].noperands == 1
				&& p->steps[k].operands[0] >= 0 && tr.uses[p->steps[k].operands[0]] == 1) tr.to_f32[k = p->steps[k].operands[0]] = 1;
		}
	}
	for (uint32_t k = 0; k < p->noutputs; k++) tr.to_f32[p->outputs[k]] = 0;
#ifdef SKEIN_GGML_CUDA_KERNELS
	if (tr.cuda) tr.sumsq_chains();
#endif
	tr.res.resize(p->nsteps);
	tr.find_lookups();
	static const bool timing = getenv("SKEIN_TIMING") != nullptr;   /* (widen round 4) stderr: where a large plan's translation time goes, by step operation */
	std::map<std::string, std::pair<double, int>> step_s;
	auto tj = std::chrono::steady_clock::now();
	if (!getenv("SKEIN_GGML_NO_JOIN") && !(pl->dev >= 0 && devs[pl->dev].unified)) tr.join_products();   /* (not where the weights are the host's: read
	                                                                                                       * where they are, a joined weight would be a copy) */
	std::map<std::string, std::pair<size_t, size_t>> per_op;   /* (count, bytes written)*/
	std::map<ggml_tensor *, uint32_t> made_by;
	ggml_tensor *last_seen = nullptr;
	static bool tm = getenv("SKEIN_GGML_TRACE") != nullptr;   /* stderr: the nodes per operation of each large plan, the time of each run */
	pl->gf = ggml_new_graph_custom(pl->gctx, nt, false);
	pl->op_prof = getenv("SKEIN_GGML_OP_TIMES") != nullptr;
	tr.gf = pl->gf;
	ggml_tensor *last_made = nullptr;
	/* (widen round 12) step_workspace(): the tensors each step's translation makes and the own operations it adds, from here on */
	std::vector<std::pair<ggml_tensor *, uint32_t>> ws_made;
	std::vector<uint64_t> ws_scratch;
	ggml_tensor *ws_cursor = nullptr;
	if (pl->step_ws) { for (ggml_tensor *t = ggml_get_first_tensor(tr.g); t; t = ggml_get_next_tensor(tr.g, t)) ws_cursor = t; ws_scratch.assign(p->nsteps, 0); }
	if (timing && !check) step_s["(join_products)"] = { std::chrono::duration<double>(std::chrono::steady_clock::now() - tj).count(), 1 };
	if (timing && !check) step_s["(before the steps)"] = { std::chrono::duration<double>(tj - t_start).count(), 1 };
	for (uint32_t i = 0; i < p->nsteps; i++) {
		auto ts = timing && !check ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
		const size_t vis_before = pl->vis_ops.size();
		bool ok = tr.step(i);
		if (pl->step_ws) {
			for (ggml_tensor *t = ws_cursor ? ggml_get_next_tensor(tr.g, ws_cursor) : ggml_get_first_tensor(tr.g); t; t = ggml_get_next_tensor(tr.g, t)) { ws_made.push_back({ t, i }); ws_cursor = t; }
#ifdef SKEIN_GGML_CUDA_KERNELS
			for (size_t k = vis_before; k < pl->vis_ops.size(); k++) ws_scratch[i] = std::max<uint64_t>(ws_scratch[i], skein_vision_scratch_need(&pl->vis_ops[k]));
#else
			(void)vis_before;
#endif
		}
		if (timing && !check) {
			auto &e = step_s[p->steps[i].op_name ? p->steps[i].op_name : "?"];
			e.first += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
			e.second++;
		}
		if (!check) {
			ggml_tensor *t = last_made ? ggml_get_next_tensor(tr.g, last_made) : ggml_get_first_tensor(tr.g);
			for (; t; t = ggml_get_next_tensor(tr.g, t)) { pl->made[t] = p->steps[i].made; last_made = t; if (pl->op_prof) pl->step_of[t] = p->steps[i].op_name ? p->steps[i].op_name : "?"; }
		}
		if (tm && !check && p->nsteps > 300) {
			ggml_tensor *t = last_seen ? ggml_get_next_tensor(tr.g, last_seen) : ggml_get_first_tensor(tr.g);
			for (; t; t = ggml_get_next_tensor(tr.g, t)) { made_by[t] = i; last_seen = t; }
		}
		if (!ok) {   /* not made: an error where it is needed */
			char w[400];
			snprintf(w, sizeof w, "step %u (%s): %s", i, p->steps[i].op_name ? p->steps[i].op_name : "?", tr.why);
			tr.lazy[i] = strncmp(tr.why, "step ", 5) ? w : tr.why;
			tr.v[i] = {};
			tr.why[0] = 0;
			/* (widen round 12) step_workspace(): a named operation this device leaves to its decomposition (under prefer 'accuracy' the attention)
			 * gets a value in its place, so that the steps reading it are measured (every step after it was not known). Not a primitive: one not
			 * made on purpose (a gather an indexed product reads in place) changes how the steps reading it are made */
			int64_t ne[4];
			const sk_step &fs = p->steps[i];
			if (pl->step_ws && fs.kind == SK_STEP_OP && SKOP_IS_NAMED(fs.op) && fs.ndim <= 4 && gtype(fs.dtype) != GGML_TYPE_COUNT && tr.ne_of(fs, ne))
				tr.v[i] = { ggml_new_tensor_4d(tr.g, gtype(fs.dtype), ne[0], ne[1], ne[2], ne[3]), fs.dtype };
			tr.why[0] = 0;
		}
	}
	if (timing && !check) {   /* the operations that took 0.1 s or more over the plan, the slowest first (a plan of a count made from a bound's: 2 ms) */
		std::vector<std::pair<double, std::string>> v;
		for (auto &e : step_s) if (e.second.first >= (pl->from ? 0.002 : 0.1)) v.push_back({ e.second.first, e.first + " (" + std::to_string(e.second.second) + ")" });
		std::sort(v.rbegin(), v.rend());
		for (auto &e : v) fprintf(stderr, "[timing] ggml: translation of %s %.2f s\n", e.second.c_str(), e.first);
	}
	for (uint32_t k = 0; k < p->noutputs; k++) {
		int32_t sl = p->outputs[k];
		Val &v = tr.v[sl];
		OutSpec o; o.step = sl;
		if (!v.t && pl->step_ws) continue;   /* (widen round 12: step_workspace() measures the steps that were made) */
		if (!v.t) {
			snprintf(why, whylen, "%s", tr.lazy[sl].empty() ? "an output is not made" : tr.lazy[sl].c_str());
			if (getenv("SKEIN_GGML_WHY")) {   /* stderr: every step not made, by reason (the error names the first only) */
				std::map<std::string, int> c;
				for (uint32_t j = 0; j < p->nsteps; j++) if (!tr.lazy[j].empty()) { const char *r = strchr(tr.lazy[j].c_str(), ':'); c[r ? r + 2 : tr.lazy[j]]++; }
				for (auto &e : c) fprintf(stderr, "ggml: %4d not made: %s\n", e.second, e.first.c_str());
			}
			return false;
		}
		int want = p->steps[sl].dtype;
		if (gtype(want) == GGML_TYPE_COUNT) { snprintf(why, whylen, "an output of dtype %s", sk_dtype_name((sk_dtype)want)); return false; }
		o.t = v.t->type == gtype(want) ? (ggml_is_contiguous(v.t) ? v.t : ggml_cont(pl->gctx, v.t)) : ggml_cast(pl->gctx, v.t, gtype(want));
		o.dt = p->steps[sl].dtype;
		o.layout = tr.heads_t.count(v.t) ? LAYOUT_HEADS_T : LAYOUT_PLAIN;
		o.zero = p->steps[sl].kind == SK_STEP_OP && p->steps[sl].op == SKOP_FULL && is_floatish(want) && p->steps[sl].fv == 0.0;
		ggml_set_output(o.t);
		ggml_build_forward_expand(pl->gf, o.t);
		/* a cache updated in place: its result is a view of the bound input */
		for (size_t q = 0; q < pl->ins.size(); q++) if (pl->ins[q].alias_target && o.t->view_src == pl->ins[q].leaf) o.alias_input = (int)q;
		o.ranged = !is_floatish(want) && want != SK_FLOAT64 && tr.out_range(sl, o.rlo, o.rhi, &o.range_k);
		if (getenv("SKEIN_GGML_GUARDS") && !is_floatish(want)) fprintf(stderr, "ggml output %u (step %d): range %d [%lld, %lld] scalar %d\n", k, sl, (int)o.ranged, (long long)o.rlo, (long long)o.rhi, o.range_k);
		pl->outs.push_back(o);
	}
	if (!tr.bad.empty()) {   /* the guarded index uses' counts, one vector: the run reads it back with the results */
		ggml_tensor *b = tr.bad[0].t;
		for (size_t k = 1; k < tr.bad.size(); k++) b = ggml_concat(pl->gctx, b, tr.bad[k].t, 0);
		pl->bad_index = b;
		for (size_t k = 0; k < tr.bad.size(); k++) for (int64_t q = 0; q < ggml_nelements(tr.bad[k].t); q++) pl->bad_index_what.push_back({ k, tr.bad[k].count });
		for (auto &e : tr.bad) pl->bad_index_msg.push_back(e.what);
		if (getenv("SKEIN_GGML_GUARDS")) for (auto &e : tr.bad) fprintf(stderr, "ggml guard (%lld nodes): %s\n", (long long)ggml_graph_n_nodes(pl->gf), e.what.c_str());
		ggml_set_output(b);
		ggml_build_forward_expand(pl->gf, b);
	}
	tr.twins_stored();
#ifdef SKEIN_GGML_CUDA_KERNELS
	if (tr.cuda && !check) own_ropes(pl);
	if (tr.cuda && pl->own_ops && !check) { fuse_matmul_adds(pl); fuse_bf16_casts(pl); fuse_gelu_colsum(pl); group_adamw(pl); group_casts(pl); }

	if (tr.cuda && !check) own_view_copies(pl);
#endif
	if (pl->step_ws) {   /* (widen round 12) step_workspace(): per step, the most memory of values that are no step's results (copies, index conversions, a
		                  * lowering's intermediates) alive while its nodes run, as ggml's allocator lays them out (the device's alignment; an operation
		                  * ggml computes in its operand's memory takes none of its own); and its own kernels' scratch. A step not made: UINT64_MAX */
		std::vector<uint64_t> &ws = *pl->step_ws;
		ws.assign(p->nsteps, 0);
		ggml_backend_buffer_type_t bt = ggml_backend_dev_buffer_type(devs[pl->dev].dev);
		auto root = [](ggml_tensor *t) { while (t && t->view_src) t = t->view_src; return t; };
		auto asz = [&](ggml_tensor *t) { return padded_size(bt, t); };
		std::unordered_map<ggml_tensor *, uint32_t> step_of;
		for (auto &m : ws_made) step_of[m.first] = m.second;
		std::unordered_set<ggml_tensor *> results;
		/* (a gather of weights and its converted copy that the placement folds away as an indexed product's, units(), but that this device makes
		 * after all: counted here. ggml-cpu has no integer product of Float16 experts, and gathers and dequantises them: 160 MB held, 64 MB of it
		 * folded out of the estimate) */
		std::vector<int32_t> unit_of(p->nsteps, -1);
		g_units(nullptr, p, unit_of.data());
		for (uint32_t i = 0; i < p->nsteps; i++) {
			const bool folded = unit_of[i] >= 0 && p->steps[i].kind == SK_STEP_OP && (p->steps[i].op == SKOP_TAKE || p->steps[i].op == SKOP_CAST);
			if (tr.v[i].t && !folded) results.insert(root(tr.v[i].t));
			for (const Val &r : tr.res[i]) if (r.t) results.insert(root(r.t));
		}
		const int nn = ggml_graph_n_nodes(pl->gf);
		std::unordered_map<ggml_tensor *, int> last, kids;
		for (int k = 0; k < nn; k++) {
			ggml_tensor *t = ggml_graph_node(pl->gf, k);
			for (int j = 0; j < GGML_MAX_SRC; j++) if (t->src[j]) { ggml_tensor *r = root(t->src[j]); last[r] = k; if (!t->view_src) kids[r]++; }
		}
		auto temp = [&](ggml_tensor *t) { return !t->view_src && t->op != GGML_OP_NONE && step_of.count(t) && !results.count(t) && !(t->flags & GGML_TENSOR_FLAG_OUTPUT); };
		std::unordered_map<ggml_tensor *, uint64_t> held;   /* the temporaries alive, their bytes */
		uint64_t live = 0;
		for (int k = 0; k < nn; k++) {
			ggml_tensor *t = ggml_graph_node(pl->gf, k);
			if (!t->view_src) {   /* (made here: in a dying operand's memory where ggml's allocator would put it) */
				ggml_tensor *took = nullptr;
				if (ggml_op_can_inplace(t->op))
					for (int j = 0; j < GGML_MAX_SRC && !took; j++) {
						ggml_tensor *q = t->src[j];
						if (q && !q->view_src && held.count(q) && last[q] == k && kids[q] == 1 && ggml_nbytes(q) == ggml_nbytes(t) && ggml_is_contiguous(q) && ggml_is_contiguous(t)) took = q;
					}
				if (took) { uint64_t b = held[took]; held.erase(took); if (temp(t)) held[t] = b; else live -= b; }
				else if (temp(t)) { held[t] = asz(t); live += held[t]; }
			}
			auto it = step_of.find(t);
			if (it != step_of.end()) ws[it->second] = std::max(ws[it->second], live);
			for (int j = 0; j < GGML_MAX_SRC; j++) {
				ggml_tensor *r = t->src[j] ? root(t->src[j]) : nullptr;
				if (r && last[r] == k && held.count(r)) { live -= held[r]; held.erase(r); }
			}
			if (held.count(t) && !last.count(t)) { live -= held[t]; held.erase(t); }   /* (read by nothing) */
		}
		*pl->step_scratch = ws_scratch;
		bool all_made = true;
		for (uint32_t i = 0; i < p->nsteps; i++) if (p->steps[i].kind == SK_STEP_OP && !tr.lazy[i].empty()) { ws[i] = UINT64_MAX; all_made = false; }
		if (pl->step_own) {   /* (widen round 15) the plan's own inputs (small ones it makes: ictx), as plan_need() counts them. Not wctx: what it
			                   * holds there besides the program's parameters is their converted forms, which the placement counts as such */
			uint64_t own = 0;
			for (ggml_tensor *t = pl->ictx ? ggml_get_first_tensor(pl->ictx) : nullptr; t; t = ggml_get_next_tensor(pl->ictx, t))
				if (!t->view_src) own += padded_size(bt, t);
			*pl->step_own = own;
		}
		if (pl->step_graph && all_made) {   /* the allocator's own figure: ggml_gallocr_reserve_n_size() of this graph, the weights and inputs marked
			                                 * as having memory of their own (as a plan's are). The walk above models liveness, not where gallocr's
			                                 * free blocks fall: Float16 experts gathered on ggml-cpu took 160 MB where the walk peaked at 128 */
			BoundMark bm(pl);
			ggml_gallocr_t ga = ggml_gallocr_new(bt);
			size_t g = 0;
			if (ga && measure_values(ga, pl->gf, nullptr, nullptr, &g)) {
				/* and what the plan holds besides the program's weights (plan_need(): its constants, made here, are no parameter of the program) */
				std::unordered_set<ggml_tensor *> params;
				for (uint32_t i = 0; i < p->nsteps; i++) if (p->steps[i].kind == SK_STEP_PARAM && tr.v[i].t) params.insert(root(tr.v[i].t));
				for (ggml_context *c : { pl->wctx, pl->ictx })
					for (ggml_tensor *t = c ? ggml_get_first_tensor(c) : nullptr; t; t = ggml_get_next_tensor(c, t))
						if (!t->view_src && !params.count(t)) { g += padded_size(bt, t);   /* (as plan_need() counts it) */
							if (getenv("SKEIN_GGML_MEMDUMP")) fprintf(stderr, "[memdump] check: a plan's own tensor %s %zu\n", ggml_type_name(t->type), ggml_nbytes(t)); }
				*pl->step_graph = g;
			}
			if (getenv("SKEIN_GGML_MEMDUMP")) fprintf(stderr, "[memdump] check graph (step_workspace): %d nodes, laid out in %zu bytes with the plan's own tensors\n", ggml_graph_n_nodes(pl->gf), g);
			if (ga) ggml_gallocr_free(ga);
		}
		return true;   /* (a measure only: the rest of a check is not asked) */
	}
	if (!made_by.empty()) {
		for (int k = 0; k < ggml_graph_n_nodes(pl->gf); k++) {
			ggml_tensor *t = ggml_graph_node(pl->gf, k);
			if (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) continue;
			auto it = made_by.find(t);
			auto &po = per_op[std::string(it == made_by.end() ? "?" : p->steps[it->second].op_name) + " -> " + ggml_op_desc(t) + " " + ggml_type_name(t->type)
				+ (t->src[0] ? std::string(" <- ") + ggml_type_name(t->src[0]->type) + (t->src[1] ? std::string(",") + ggml_type_name(t->src[1]->type) : std::string()) : std::string())];
			po.first++; po.second += ggml_nbytes(t);
		}
		for (auto &e : per_op) fprintf(stderr, "op %5zu %9.1f MB %s\n", e.second.first, e.second.second / 1048576.0, e.first.c_str());
	}
	if (getenv("SKEIN_GGML_NODES") && !check)   /* stderr: the nodes (debugging) */
		for (int k = 0; k < ggml_graph_n_nodes(pl->gf); k++) {
			ggml_tensor *t = ggml_graph_node(pl->gf, k);
			int vk = 0;   /* (an own vision op's kind, and each source's node number: whose bytes it reads) */
			if (own_op(t)) for (const VisOp &x : pl->vis_ops) if ((const void *)&x == custom_params(t).userdata) vk = x.kind;
			if (vk) fprintf(stderr, "vis%d ", vk);
			for (int j = 0; j < GGML_MAX_SRC && t->src[j]; j++) for (int q = 0; q < k; q++) if (ggml_graph_node(pl->gf, q) == t->src[j]) { fprintf(stderr, "s%d=%d ", j, q); break; }
			fprintf(stderr, "node %d %s %s [%lld %lld %lld %lld] <-", k, ggml_op_desc(t), ggml_type_name(t->type), (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
			for (int j = 0; j < GGML_MAX_SRC && t->src[j]; j++) fprintf(stderr, " %s:%s[%lld %lld %lld %lld]/%zu,%zu", ggml_op_desc(t->src[j]), ggml_type_name(t->src[j]->type), (long long)t->src[j]->ne[0], (long long)t->src[j]->ne[1], (long long)t->src[j]->ne[2], (long long)t->src[j]->ne[3], t->src[j]->nb[0], t->src[j]->nb[1]);
			fprintf(stderr, "\n");
		}
	if (!pl->slot_views.empty()) {   /* the views of slot views (Plan::slot_deps) */
		std::map<ggml_tensor *, std::pair<size_t, size_t>> dep;   /* tensor -> (its slot view, offset within it) */
		for (size_t q = 0; q < pl->slot_views.size(); q++) dep[pl->slot_views[q].view] = { q, 0 };
		auto is_view = [](const ggml_tensor *t) { return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE; };
		for (int pass = 0; pass < 4; pass++)
			for (int k = 0; k < ggml_graph_n_nodes(pl->gf); k++) {
				ggml_tensor *n = ggml_graph_node(pl->gf, k);
				for (int j = -1; j < GGML_MAX_SRC; j++) {
					ggml_tensor *x = j < 0 ? n : n->src[j];
					if (!x || dep.count(x) || !is_view(x) || !x->src[0]) continue;
					auto it = dep.find(x->src[0]);
					if (it == dep.end()) continue;
					const SlotView &sv = pl->slot_views[it->second.first];
					dep[x] = { it->second.first, x->view_offs - sv.view->view_offs };
					pl->slot_deps.push_back({ x, it->second.first, x->view_offs - sv.view->view_offs });
				}
			}
	}
	for (int k = 0; k < ggml_graph_n_nodes(pl->gf); k++) {   /* what this device's ggml runs */
		ggml_tensor *t = ggml_graph_node(pl->gf, k);
		if (!own_op(t) && !ggml_backend_supports_op(backend_of(pl->dev), t)) { snprintf(why, whylen, "ggml on %s does not run %s of %s [%lld, %lld, %lld, %lld] (from %s)", devs[pl->dev].name.c_str(), ggml_op_desc(t), ggml_type_name(t->type), (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], t->src[0] ? ggml_type_name(t->src[0]->type) : "-"); return false; }
	}
	return true;
}

bool translate(Plan *pl, const sk_program *p0, bool check, char *why, size_t whylen)
{
	tl_bake_srcs.clear();
	tl_translating = true; tl_translating_step = -1; tl_translating_at = nullptr;
	Squeezed sq;   /* (here: the step a refusal names is one of its steps, read below after translate_impl() has returned; ASan) */
	try {
		bool ok = translate_impl(pl, p0, sq, check, why, whylen);
		tl_translating = false;
		return ok;
	} catch (const GgmlRefused &e) {
		tl_translating = false;
		const sk_step *s = tl_translating_at;
		std::string dims;
		for (int d = 0; s && d < s->ndim && d < SK_MAX_NDIM; d++) dims += (d ? "," : "") + std::to_string(s->dims ? s->dims[d] : -1);
		for (int k = 0; s && k < (int)s->noperands; k++) {   /* (and its operands': what ggml was handed) */
			const sk_step &o = sq.p.steps[s->operands[k]];   /* (the program translated: s is its step) */
			dims += k ? "; " : "] from [";
			for (int d = 0; d < o.ndim && d < SK_MAX_NDIM; d++) dims += (d ? "," : "") + std::to_string(o.dims ? o.dims[d] : -1);
			if (k + 1 == (int)s->noperands) dims += "]";
		}
		snprintf(why, whylen, "ggml refused the shapes of step %d (operation %d, dims [%s], %d operands): %s", tl_translating_step, s ? (int)s->op : -1, dims.c_str(), s ? (int)s->noperands : 0, e.what());
		return false;
	}
}

/* ---- run ---- */

void scalar_into(ggml_tensor *t, const sk_scalar &sc, int dt, std::pair<int, uint32_t> &held, bool fresh)
{
	float f = dt >= 0 && dt != SK_FLOAT32 && dt != SK_FLOAT16 && dt != SK_BFLOAT16 && dt != SK_FLOAT64 ? (float)sc.i : once(sc.d, dt);
	uint32_t bits;
	memcpy(&bits, &f, 4);
	if (!fresh && bits == held.second) return;
	ggml_backend_tensor_set(t, &f, 0, 4);
	held.second = bits;
}

/* every element of a small integer input (host Int64 or Int32, or a ggml tensor holding Int32) */
std::vector<int64_t> read_i64s(const DLManagedTensorVersioned *t)
{
	const DLTensor &d = t->dl_tensor;
	int64_t n = 1;
	for (int k = 0; k < d.ndim; k++) n *= d.shape[k];
	std::vector<int64_t> v((size_t)n);
	if (d.device.device_type == kDLCPU) {
		const uint8_t *p = (const uint8_t *)d.data + d.byte_offset;
		bool u = d.dtype.code == kDLUInt;
		for (int64_t k = 0; k < n; k++)
			switch (d.dtype.bits) {   /* (the narrow integers too: round 73, a UInt8 index of 254 was not checked and ggml-cpu aborted) */
			case 64: memcpy(&v[k], p + 8 * k, 8); break;
			case 32: { int32_t x; memcpy(&x, p + 4 * k, 4); v[k] = u ? (int64_t)(uint32_t)x : x; break; }
			case 16: { int16_t x; memcpy(&x, p + 2 * k, 2); v[k] = u ? (int64_t)(uint16_t)x : x; break; }
			default: v[k] = u ? (int64_t)p[k] : (int64_t)(int8_t)p[k]; break;
			}
	} else {
		int64_t first = 0;
		GT *gt = gt_of(t);
		if (!gt) gt = gt_view_of(t, &first);   /* (compiler 4: rows of a device tensor, a pipeline piece's) */
		if (gt && (first == 0 || gt->t->type == GGML_TYPE_I32)) {
			gt_wait_w(gt);
			std::vector<int32_t> x((size_t)n);
			if (n) ggml_backend_tensor_get(gt->t, x.data(), (size_t)first * 4, (size_t)n * 4);
			for (int64_t k = 0; k < n; k++) v[k] = x[k];
		}
	}
	return v;
}

int64_t read_i64(const DLManagedTensorVersioned *t)
{
	int64_t v = 0;
	const DLTensor &d = t->dl_tensor;
	if (d.device.device_type == kDLCPU) {
		const uint8_t *p = (const uint8_t *)d.data + d.byte_offset;
		if (d.dtype.bits == 64) memcpy(&v, p, 8); else { int32_t x; memcpy(&x, p, 4); v = x; }
	} else if (GT *gt = gt_of(t)) {
		gt_wait_w(gt);
		int32_t x;
		ggml_backend_tensor_get(gt->t, &x, 0, 4);
		v = x;
	}
	return v;
}

/* debugging (SKEIN_GGML_EXPORT=file): the graph of a run before it computes, for plugins/ggml/repro/replay.c to run with plain ggml: every tensor
 * (nodes, and the leaves and views they read) with its op, type, shape, strides, op_params, flags, sources and view; the bytes of the leaves.
 * Format: "SKGG" u32 version, u32 count, records { i32 op, i32 type, i64 ne[4], u64 nb[4], i32 op_params[16], i32 flags, i32 src[10], i32 view_src,
 * u64 view_offs, char name[64], u8 is_node, i32 buffer group (-1: a view), u64 offset in it, u64 its size, u64 nbytes of data that follows (leaves) }, then u32 n_nodes, i32 node index per node. */
void export_graph(ggml_cgraph *gf, const char *path)
{
	std::map<ggml_tensor *, int32_t> id;
	std::vector<ggml_tensor *> all;
	std::set<ggml_tensor *> opened;
	auto add = [&](ggml_tensor *root) {   /* sources before their readers, without recursion (the graphs are thousands deep) */
		std::vector<std::pair<ggml_tensor *, bool>> st{ { root, false } };
		while (!st.empty()) {
			auto [t, expanded] = st.back();
			st.pop_back();
			if (!t || id.count(t)) continue;
			if (expanded) { id[t] = (int32_t)all.size(); all.push_back(t); continue; }
			if (!opened.insert(t).second) continue;   /* its sources are on the stack already */
			st.push_back({ t, true });
			for (int j = 0; j < GGML_MAX_SRC; j++) if (t->src[j] && !id.count(t->src[j])) st.push_back({ t->src[j], false });
			if (t->view_src && !id.count(t->view_src)) st.push_back({ t->view_src, false });
		}
	};
	for (int k = 0; k < ggml_graph_n_nodes(gf); k++) add(ggml_graph_node(gf, k));
	std::set<ggml_tensor *> nodes;
	for (int k = 0; k < ggml_graph_n_nodes(gf); k++) nodes.insert(ggml_graph_node(gf, k));
	FILE *f = fopen(path, "wb");
	if (!f) return;
	uint32_t ver = 3, n = (uint32_t)all.size();
	std::map<ggml_backend_buffer_t, int32_t> groups;   /* the buffers the leaves live in (weights, inputs, caches bound per run) */
	fwrite("SKGG", 1, 4, f); fwrite(&ver, 4, 1, f); fwrite(&n, 4, 1, f);
	for (ggml_tensor *t : all) {
		int32_t op = t->op, type = t->type, src[10], vs = t->view_src ? id[t->view_src] : -1, flags = t->flags;
		for (int j = 0; j < 10; j++) src[j] = j < GGML_MAX_SRC && t->src[j] ? id[t->src[j]] : -1;
		uint64_t nb[4] = { t->nb[0], t->nb[1], t->nb[2], t->nb[3] }, vo = t->view_offs;
		char name[64] = {0};
		snprintf(name, sizeof name, "%s", t->name);
		uint8_t is_node = nodes.count(t) ? 1 : 0;
		bool leaf = !is_node && !t->view_src && t->op == GGML_OP_NONE;
		uint64_t bytes = leaf && t->buffer ? ggml_nbytes(t) : 0;
		fwrite(&op, 4, 1, f); fwrite(&type, 4, 1, f); fwrite(t->ne, 8, 4, f); fwrite(nb, 8, 4, f); fwrite(t->op_params, 4, 16, f); fwrite(&flags, 4, 1, f);
		bool placed = t->buffer && !t->view_src;   /* leaves and the nodes the allocator placed: the buffer and the offset in it */
		int32_t group = placed ? (groups.count(t->buffer) ? groups[t->buffer] : (groups[t->buffer] = (int32_t)groups.size())) : -1;
		uint64_t offs = placed ? (uint64_t)((uint8_t *)t->data - (uint8_t *)ggml_backend_buffer_get_base(t->buffer)) : 0, bsize = placed ? ggml_backend_buffer_get_size(t->buffer) : 0;
		fwrite(src, 4, 10, f); fwrite(&vs, 4, 1, f); fwrite(&vo, 8, 1, f); fwrite(name, 1, 64, f); fwrite(&is_node, 1, 1, f); fwrite(&group, 4, 1, f);
		fwrite(&offs, 8, 1, f); fwrite(&bsize, 8, 1, f); fwrite(&bytes, 8, 1, f);
		if (bytes) { std::vector<uint8_t> b(bytes); ggml_backend_tensor_get(t, b.data(), 0, bytes); fwrite(b.data(), 1, bytes, f); }
	}
	uint32_t nn = (uint32_t)ggml_graph_n_nodes(gf);
	fwrite(&nn, 4, 1, f);
	for (uint32_t k = 0; k < nn; k++) { int32_t i = id[ggml_graph_node(gf, (int)k)]; fwrite(&i, 4, 1, f); }
	fclose(f);
	fprintf(stderr, "ggml plugin: the graph (%u tensors, %u nodes) written to %s\n", n, nn, path);
}

/* a node that computes nothing (a view, a reshape, a permute: its memory is its source's) */
bool no_op(const ggml_tensor *t) { return t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE; }
/* (widen round 11) does node t write into x's memory: a view of x that is an operation (ggml's in-place forms), or an optimizer step, which
 * updates its parameter and moments where they are */
static bool writes_into(const ggml_tensor *t, const ggml_tensor *x)
{
	if (t->view_src == x && !no_op(t)) return true;
	if (t->op == GGML_OP_OPT_STEP_ADAMW) return t->src[0] == x || t->src[2] == x || t->src[3] == x;
	if (t->op == GGML_OP_OPT_STEP_SGD) return t->src[0] == x;
	return false;
}
/* (widen round 11) the copy whose memory a result is: the result itself, or the copy it is a view of whole (AdamW's result: a view of its
 * copy of the weights); nullptr if neither is a ggml_cont */
static ggml_tensor *copy_root(ggml_tensor *t)
{
	ggml_tensor *b = t->view_src && t->view_offs == 0 && t->view_src->type == t->type && ggml_nbytes(t->view_src) == ggml_nbytes(t) ? t->view_src : t;
	return b->op == GGML_OP_CONT ? b : nullptr;
}
/* (widen round 11) a contiguous copy of an input's memory (ggml_cont of the leaf or of a view of all of it, of its type), which a run may make
 * nothing by computing it in the input's memory */
static bool copy_of(const ggml_tensor *b, const ggml_tensor *leaf)
{
	const ggml_tensor *s = b->op == GGML_OP_CONT ? b->src[0] : nullptr;
	return s && (s == leaf || (s->view_src == leaf && s->view_offs == 0)) && s->type == b->type && ggml_is_contiguous(s) && ggml_nbytes(s) == ggml_nbytes(b) && ggml_nbytes(leaf) == ggml_nbytes(b);
}

/* a write in place after every read of the memory it writes. A node that writes into memory it does not own (set_rows into a slot pool,
 * attention_kv's caches, an optimizer step's state: its result a view of that memory) and a node that reads the same memory without being
 * downstream of the write have no edge between them in ggml's graph, and an order made for memory (order_for_memory()) or by expanding the
 * results one after another may put the write first. Round 46: a Qwen3.5 prefill of 3 or more tokens wanting only the new states wrote a
 * layer's convolution state (new = the last 3 rows of [old; x]: x alone, so the old state, read by the convolution, is not upstream of the
 * write) before the convolution read the old one, on the Mac, where the allocator measured another order smallest. The nodes are put in a
 * stable topological order (the order they had, where the edges allow) with an edge from each such read to the write */
static ggml_tensor *gf_node(Plan *pl, int k) { return ggml_graph_node(pl->gf, k); }

void group_together(Plan *pl, ggml_cgraph *gf);
void writes_after_reads(ggml_cgraph *gf, std::vector<Plan::StatePair> *pairs)
{
	const int n = ggml_graph_n_nodes(gf);
	std::unordered_map<const ggml_tensor *, int> at;
	for (int k = 0; k < n; k++) at[ggml_graph_node(gf, k)] = k;
	auto mem = [](const ggml_tensor *t) { return t->view_src ? t->view_src : t; };
	std::unordered_map<const ggml_tensor *, std::vector<int>> writers;   /* memory -> the nodes that write into it */
	for (int k = 0; k < n; k++) { ggml_tensor *t = ggml_graph_node(gf, k); if (t->view_src && !no_op(t)) writers[t->view_src].push_back(k); }
	if (pairs) for (Plan::StatePair &sp : *pairs) {   /* (a result that may compute into an input's memory: a writer of it, unless it reads it itself) */
		sp.ok = false;
		auto it = at.find(sp.out);
		if (it == at.end()) continue;
		if (sp.copy) {   /* (widen round 11) a copy of the input computed as nothing in its memory: the nodes that write into the copy write the input */
			for (int k = 0; k < n; k++) if (writes_into(ggml_graph_node(gf, k), sp.out)) writers[sp.in].push_back(k);
			sp.ok = true;
			continue;
		}
		bool reads = false;
		for (int j = 0; j < GGML_MAX_SRC && !reads; j++) reads = sp.out->src[j] && mem(sp.out->src[j]) == sp.in;
		if (reads) continue;
		writers[sp.in].push_back(it->second);
		sp.ok = true;
	}
	if (writers.empty()) return;
	std::vector<std::vector<int>> next(n);   /* data edges and the added ones */
	std::vector<int> need(n, 0);
	for (int k = 0; k < n; k++) {
		ggml_tensor *t = ggml_graph_node(gf, k);
		for (int j = 0; j < GGML_MAX_SRC; j++) if (t->src[j] && t->src[j] != t) { auto it = at.find(t->src[j]); if (it != at.end()) { next[it->second].push_back(k); need[k]++; } }
	}
	bool added = false;
	/* (compiler round 4) the nodes that read each written memory, found once; and per write a walk downstream that ends when it has met them all.
	 * Before, every write walked all of its downstream nodes and then looked at every node of the graph: 4-5 ms of the 8B's 15 ms plan of a
	 * token count */
	std::unordered_map<const ggml_tensor *, std::vector<int>> readers;
	for (int k = 0; k < n; k++) {
		ggml_tensor *t = ggml_graph_node(gf, k);
		if (no_op(t)) continue;
		for (int j = 0; j < GGML_MAX_SRC; j++) {
			if (!t->src[j] || t->src[j] == t) continue;
			auto it = writers.find(mem(t->src[j]));
			if (it == writers.end()) continue;
			std::vector<int> &r = readers[it->first];
			if (r.empty() || r.back() != k) r.push_back(k);
		}
	}
	std::vector<int> down(n, 0), rmark(n, 0);   /* (stamps: the write that marked them) */
	int stamp = 0;
	static const std::vector<int> none;
	for (auto &[m, ws] : writers) for (int w : ws) {
		stamp++;
		auto ri = readers.find(m);
		const std::vector<int> &rs = ri == readers.end() ? none : ri->second;
		size_t left = 0;
		for (int r : rs) if (r != w && rmark[r] != stamp) { rmark[r] = stamp; left++; }
		std::vector<int> stk{ w };   /* the nodes downstream of the write: they read what it wrote */
		while (!stk.empty() && left) {
			int x = stk.back(); stk.pop_back();
			for (int y : next[x]) if (down[y] != stamp) { down[y] = stamp; stk.push_back(y); if (rmark[y] == stamp && !--left) break; }
		}
		Plan::StatePair *sp = nullptr;
		if (pairs) for (Plan::StatePair &q : *pairs) if (q.ok && q.in == m && at.count(q.out) && (at[q.out] == w || (q.copy && writes_into(ggml_graph_node(gf, w), q.out)))) sp = &q;
		for (int k : rs) {
			if (k == w) continue;
			const bool dn = down[k] == stamp;
			if (dn && sp) sp->ok = false;   /* (the input read after the result is made, from it: not in place) */
			if (!dn) { next[k].push_back(w); need[w]++; added = true; }
		}
	}
	if (!added) return;
	std::priority_queue<int, std::vector<int>, std::greater<int>> ready;
	for (int k = 0; k < n; k++) if (!need[k]) ready.push(k);
	std::vector<ggml_tensor *> order;
	while (!ready.empty()) { int k = ready.top(); ready.pop(); order.push_back(ggml_graph_node(gf, k)); for (int y : next[k]) if (!--need[y]) ready.push(y); }
	if ((int)order.size() != n) {   /* (a cycle: a read downstream of another write of the same memory; left as it is) */
		if (pairs) for (Plan::StatePair &q : *pairs) q.ok = false;
		return;
	}
	for (int k = 0; k < n; k++) gf->nodes[k] = order[k];
}

/* the plan's state pairs set (a run's binding found others than it has, or the plan is made knowing them: declare_pairs()): each result's node
 * after every read of its input, and a state made by a contiguous copy turned into ggml's copy into the input's memory */
static void set_state_pairs(Plan *pl, const std::vector<Plan::StatePair> &want)
{
	for (OutSpec &o : pl->outs) if (o.into && o.t->src[1] == o.into) { o.t->op = GGML_OP_CONT; o.t->src[1] = nullptr; o.t->flags = o.into_flags; }
	if ((int)pl->declared_order.size() == ggml_graph_n_nodes(pl->gf)) for (int k = 0; k < ggml_graph_n_nodes(pl->gf); k++) pl->gf->nodes[k] = pl->declared_order[k];   /* (compiler round 14: the order the declared pairs changed) */
	pl->declared_order.clear();
	pl->state_pairs = want;
	writes_after_reads(pl->gf, &pl->state_pairs);
	group_together(pl, pl->gf);
	/* (round 84) a state computed in place by a contiguous copy: ggml's copy into a view of the input's memory, the same work, the
	 * form a backend fuses into the node that makes the state (ggml-cuda's gated_delta_net writes it there itself; the copy was a 1 MB
	 * memcpy per layer of Qwen3.5-0.8B, 18 of them per token). Its view follows the node's memory at every run */
	if (!pl->own_ops) for (const Plan::StatePair &sp : pl->state_pairs) {
		if (!sp.ok || sp.copy || sp.out->op != GGML_OP_CONT || !ggml_is_contiguous(sp.out)) continue;
		ggml_tensor *src = sp.out->src[0], *prod = src->view_src ? src->view_src : src;
		bool conv = false;
		for (OutSpec &o : pl->outs) {
			if (o.t != sp.out || o.no_into) continue;
			conv = true;
			if (!o.into) {
				if (!pl->xctx) { ggml_init_params xp = { pl->outs.size() * ggml_tensor_overhead(), nullptr, true }; pl->xctx = ggml_init(xp); }
				const int64_t *ne = o.t->ne;
				o.into = ggml_view_3d(pl->xctx, sp.in, ne[0] * ne[1] * ne[2], ne[3], 1, ggml_row_size(o.t->type, ne[0] * ne[1] * ne[2]), ggml_nbytes(o.t), 0);
			}
			o.t->op = GGML_OP_CPY;
			o.t->src[1] = o.into;
			o.into_flags = o.t->flags;   /* (not a result in the graph's memory: in the destination's, which the graph does not lay out; a
			                                result is the graph's output, and ggml-cuda fuses only a copy that is not) */
			o.t->flags &= ~GGML_TENSOR_FLAG_OUTPUT;
		}
		if (!conv) continue;
		/* next to the node it copies: nothing between them reads the input's memory, so the write may come that early; a
		 * backend fuses only a copy that follows its producer */
		const int n = ggml_graph_n_nodes(pl->gf);
		int w = -1, at = -1;
		for (int k = 0; k < n; k++) { if (gf_node(pl, k) == sp.out) w = k; if (gf_node(pl, k) == prod) at = k; }
		if (w < 0 || at < 0 || at + 1 >= w) continue;
		bool reads = false;   /* (or writes: an in-place op on the producer's memory after it, another write into the input's) */
		for (int k = at + 1; k < w && !reads; k++) {
			ggml_tensor *t = gf_node(pl, k);
			reads = !no_op(t) && (t->view_src == prod || t->view_src == sp.in || t->view_src == sp.out);
			for (int j = 0; j < GGML_MAX_SRC && !reads; j++) reads = t->src[j] && (t->src[j] == sp.in || t->src[j]->view_src == sp.in || t->src[j] == sp.out || t->src[j]->view_src == sp.out);
		}
		if (reads) continue;
		for (int k = w; k > at + 1; k--) pl->gf->nodes[k] = pl->gf->nodes[k - 1];
		pl->gf->nodes[at + 1] = sp.out;
	}
	pl->allocated = false;
}

/* (round 84) per input, whether a result is it or a view of it; per result, whether another result is its node */
static void view_flags(Plan *pl)
{
	if (pl->in_viewed.size() != pl->ins.size() || pl->out_twice.size() != pl->outs.size()) {   /* (once: a result that is a view of the old state is copied out after the
		 * run, when the state holds the new value. round 103: also for a plan without inputs, whose out_twice was never made: a destination on the device read past it) */
		pl->in_viewed.assign(pl->ins.size(), 0);
		for (size_t q = 0; q < pl->ins.size(); q++) for (const OutSpec &o2 : pl->outs) pl->in_viewed[q] |= pl->ins[q].leaf && (o2.t == pl->ins[q].leaf || o2.t->view_src == pl->ins[q].leaf);
		pl->out_twice.assign(pl->outs.size(), 0);
		for (size_t k = 0; k < pl->outs.size(); k++) for (size_t j = 0; j < pl->outs.size(); j++) pl->out_twice[k] |= j != k && pl->outs[j].t == pl->outs[k].t;
	}
}

/* (compiler round 14) the state pairs of the plan's option in_place, made as a run's binding makes them from a destination that is an input's
 * memory (run(): the same conditions, the destination taken to be the input as it is); and the results that run will then compute there */
static void declare_pairs(Plan *pl)
{
	view_flags(pl);
	std::sort(pl->declared.begin(), pl->declared.end());
	std::vector<Plan::StatePair> want;
	auto fits = [&](const OutSpec &o, ggml_tensor *b) { return o.alias_input < 0 && !(o.t->view_src && !b) && o.t->op != GGML_OP_NONE && ggml_is_contiguous(o.t); };
	for (auto &d : pl->declared) {
		if (d.first < 0 || (size_t)d.first >= pl->outs.size()) continue;
		OutSpec &o = pl->outs[d.first];
		ggml_tensor *b = copy_root(o.t);
		if (!fits(o, b)) continue;
		for (size_t q = 0; q < pl->ins.size(); q++) {
			const InSpec &is = pl->ins[q];
			if (is.index != d.second || is.alias_target || !is.leaf || ggml_nbytes(is.leaf) != ggml_nbytes(o.t) || is.leaf->type != o.t->type || is.layout != o.layout || pl->in_viewed[q]) continue;
			if (b && copy_of(b, is.leaf) && !getenv("SKEIN_GGML_NO_COPY_IN_PLACE")) want.push_back({ b, is.leaf, false, true });
			else if (!o.t->view_src) want.push_back({ o.t, is.leaf, false });
		}
	}
	if (want.empty()) return;
	std::vector<ggml_tensor *> order(pl->gf->nodes, pl->gf->nodes + ggml_graph_n_nodes(pl->gf));
	set_state_pairs(pl, want);
	pl->declared_order = std::move(order);
	std::map<int, int> times;   /* an input given as the destination of two results: copied after the run */
	for (auto &d : pl->declared) times[d.second]++;
	for (auto &d : pl->declared) {
		if (d.first < 0 || (size_t)d.first >= pl->outs.size() || pl->out_twice[d.first] || times[d.second] > 1) continue;
		OutSpec &o = pl->outs[d.first];
		ggml_tensor *b = copy_root(o.t);
		const Plan::StatePair *cp = nullptr, *in = nullptr;
		if (b) for (const Plan::StatePair &sp : pl->state_pairs) if (sp.ok && sp.copy && sp.out == b) cp = &sp;
		if (!fits(o, cp ? b : nullptr)) continue;
		for (const Plan::StatePair &sp : pl->state_pairs) if (sp.ok && sp.out == (cp ? cp->out : o.t)) for (const InSpec &is : pl->ins) if (is.index == d.second && sp.in == is.leaf) in = &sp;
		if (!in) continue;
		ggml_tensor *t = cp ? cp->out : o.t;
		bool had = false;
		for (auto &x : pl->declared_bound) had |= x.first == t;
		if (!had) pl->declared_bound.push_back({ t, cp != nullptr });
	}
}



#ifdef SKEIN_GGML_CUDA_KERNELS
/* (compiler 4) A product's BFloat16 copy of a value (VIS_TO_BF16, own_matmul()'s to16) written by a node that passes over the value anyway: the
 * column sum read of the same value (a bias's gradient: the residual stream's, gelu's and attention's gradients are summed and cast for two
 * products each), else its producer, a layer_norm, whose result is otherwise read by the products only (then only the copy is written). The
 * copy is the same rounding (to nearest even) as the cast's. The cast node stays the tensor of the copy: it reads nothing and is filled (not
 * run); the writer takes it as a source (it is allocated before the writer and alive through its readers) and each reader of the copy takes the
 * writer as a source (it runs after the copy is written), so every order the graph's later passes make respects both. A training step of the
 * chess encoder: 100 of its 150 casts each step (the rest are of the weights). Torch's autocast: the cast is a kernel of its own too */
/* (compiler 4) the add that reads a product of views (VIS_MATMUL, a Float32 result) and nothing else does, in the product's epilogue (matmul_lt(),
 * cuBLASLt's, as PyTorch's addmm and its linear's bias): a bias [M] added to each of the result's columns, or a value of the result's size added
 * (beta 1). The add's node becomes a view of the product's bytes; the bias or value a source of the product, and the nodes put in an order where
 * each comes after its sources. A chess encoder's step: the 13 bias adds of its qkv and head products */
/* (compiler 4) a step's AdamW updates as torch's fused (multi-tensor) AdamW: the plugin's updates (VIS_ADAMW) that share their hyperparameters
 * (one vector: a step's) and whose weights' copy, moments and result nothing else in the graph reads run in launches of MT_MAX tensors
 * (VisOp::group), at the place of the last of each (group_together()). They allocate nothing (each updates its copies in place), so the
 * gradients they read are kept until the launch. The chess step's 153 updates were 153 launches */
static void group_adamw(Plan *pl)
{
	constexpr size_t MT_MAX = 48;   /* (vision.cu's) */
	ggml_cgraph *gf = pl->gf;
	const int n = ggml_graph_n_nodes(gf);
	std::unordered_map<const void *, VisOp *> vo;
	for (VisOp &x : pl->vis_ops) vo[&x] = &x;
	auto vis = [&](const ggml_tensor *t) -> VisOp * { if (!own_op(t)) return nullptr; auto it = vo.find(custom_params(t).userdata); return it == vo.end() ? nullptr : it->second; };
	auto base = [](const ggml_tensor *t) { while (t && t->view_src) t = t->view_src; return t; };
	std::unordered_map<const ggml_tensor *, std::unordered_set<const ggml_tensor *>> rd;
	for (int k = 0; k < n; k++) {
		ggml_tensor *t = ggml_graph_node(gf, k);
		for (int j = 0; j < GGML_MAX_SRC; j++) if (t->src[j]) rd[base(t->src[j])].insert(t);
		if (t->view_src) rd[base(t)].insert(t);
	}
	std::unordered_map<const ggml_tensor *, int> at;
	for (int k = 0; k < n; k++) at[ggml_graph_node(gf, k)] = k;
	std::map<const ggml_tensor *, std::vector<ggml_tensor *>> by;   /* (by the hyperparameters' vector, in the graph's order) */
	std::vector<const ggml_tensor *> keys;
	for (int k = 0; k < n; k++) {
		ggml_tensor *u = ggml_graph_node(gf, k);
		VisOp *o = vis(u);
		if (!o || o->kind != VIS_ADAMW || o->filled || !o->group.empty() || !u->src[4]) continue;
		/* p's copy, m and v: read by u, or after it by a node nothing reads (the result's conversion to a BFloat16 weight or moment, which
		 * group_together() moves after the launch); the gradient: by any */
		bool alone = true;
		for (int j = 0; j < 4 && alone; j++) {
			if (j == 1) continue;
			for (const ggml_tensor *r : rd[base(u->src[j])]) {
				if (r == u) continue;
				auto it = at.find(r);
				const auto rr = rd.find(r);
				if (it == at.end() || it->second < k || r->view_src || (rr != rd.end() && !rr->second.empty())) { alone = false; break; }
			}
		}
		if (!alone) continue;
		if (!by.count(u->src[4])) keys.push_back(u->src[4]);
		by[u->src[4]].push_back(u);
	}
	for (const ggml_tensor *key : keys) {
		const std::vector<ggml_tensor *> &all = by[key];
		if (all.size() < 2) continue;
		for (size_t a = 0; a < all.size(); a += MT_MAX) {
			std::vector<ggml_tensor *> gr(all.begin() + (long)a, all.begin() + (long)std::min(all.size(), a + MT_MAX));
			VisOp *last = vis(gr.back());
			last->group = gr;
			for (ggml_tensor *u : gr) last->group_ops.push_back(vis(u));
			for (size_t q = 0; q + 1 < gr.size(); q++) vis(gr[q])->filled = true;
			pl->mt_adamw[0] += (int)gr.size();
			pl->mt_adamw[1]++;
		}
	}
}

/* (compiler 4) the BFloat16 copies of the run's Float32 inputs (an autocast step's weights, cast for its products: the chess step's 74) in
 * launches of up to MT_MAX (VisOp::group), as torch's foreach kernels: each copy was a launch of a few microseconds' work. A group's nodes are
 * moved together to the place of its first, which is valid as each reads an input of the run only (made before any node) and is read after
 * its own place; the last runs the group's work, the others are filled. The same conversion (rounded to nearest even): the same bits */
static void group_casts(Plan *pl)
{
	constexpr size_t MT_MAX = 48;   /* (vision.cu's) */
	ggml_cgraph *gf = pl->gf;
	const int n = ggml_graph_n_nodes(gf);
	std::unordered_map<const void *, VisOp *> vo;
	for (VisOp &x : pl->vis_ops) vo[&x] = &x;
	auto vis = [&](const ggml_tensor *t) -> VisOp * { if (!own_op(t)) return nullptr; auto it = vo.find(custom_params(t).userdata); return it == vo.end() ? nullptr : it->second; };
	auto base = [](const ggml_tensor *t) { while (t && t->view_src) t = t->view_src; return t; };
	std::unordered_set<const ggml_tensor *> node;
	for (int k = 0; k < n; k++) node.insert(ggml_graph_node(gf, k));
	std::vector<ggml_tensor *> all;
	for (int k = 0; k < n; k++) {
		ggml_tensor *c = ggml_graph_node(gf, k);
		VisOp *o = vis(c);
		if (!o || o->kind != VIS_TO_BF16 || o->filled || !o->group.empty() || !c->src[0] || c->src[1]) continue;
		const ggml_tensor *x = c->src[0], *b = base(x);
		if (node.count(x) || node.count(b) || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || ggml_nelements(x) != o->N) continue;
		all.push_back(c);
	}
	if (all.size() < 2) return;
	std::unordered_map<const ggml_tensor *, ggml_tensor *> first;   /* (each member: its group's first node) */
	for (size_t a = 0; a < all.size(); a += MT_MAX) {
		std::vector<ggml_tensor *> gr(all.begin() + (long)a, all.begin() + (long)std::min(all.size(), a + MT_MAX));
		if (gr.size() < 2) break;
		VisOp *last = vis(gr.back());
		last->group = gr;
		for (ggml_tensor *u : gr) { last->group_ops.push_back(vis(u)); first[u] = gr.front(); }
		for (size_t q = 0; q + 1 < gr.size(); q++) vis(gr[q])->filled = true;
		pl->mt_casts[0] += (int)gr.size();
		pl->mt_casts[1]++;
	}
	std::vector<ggml_tensor *> order;
	order.reserve((size_t)n);
	for (int k = 0; k < n; k++) {
		ggml_tensor *t = ggml_graph_node(gf, k);
		auto it = first.find(t);
		if (it == first.end()) { order.push_back(t); continue; }
		if (it->second != t) continue;   /* (placed with its group's first) */
		for (const VisOp &x : pl->vis_ops) if (!x.group.empty() && x.group.front() == t) { for (ggml_tensor *u : x.group) order.push_back(u); break; }
	}
	for (int k = 0; k < n; k++) gf->nodes[k] = order[(size_t)k];   /* (each node once: a member at its group's first's place) */
}


/* (compiler 4) ggml's ROPE and ROPE_BACK between Float32 and BFloat16 (autocast: a Float32 q, the norm's scale, rope, then BFloat16 for attention;
 * attention_grad's BFloat16 dq widened for ROPE_BACK) made the plugin's rope (VIS_ROPE: gdn_slots.cu, ggml's arithmetic) in place of ggml's node:
 * ggml's API gives rope the dtype of its input, so a conversion of its own ran after the forward and before the gradient (Qwen3-0.6B: 112 launches
 * a training step; torch.compile's Inductor writes the BFloat16 in the rope's kernel). The forward then writes the BFloat16 copy its readers
 * read (fuse_bf16_casts(), y16_src); the gradient reads dy's BFloat16 where the widening's only reader is it (the widening filled: not run).
 * Only ROPE of what the plugin's translation makes: no rotary offset, freq_scale 1, no extrapolation, the halves or pairs; anything else, and
 * a rope with no conversion next to it, stays ggml's */
static void own_ropes(Plan *pl)
{
#ifdef SKEIN_GGML_CUDA_KERNELS
	ggml_cgraph *gf = pl->gf;
	const int n = gf ? ggml_graph_n_nodes(gf) : 0;
	std::unordered_map<const void *, VisOp *> vo;
	for (VisOp &x : pl->vis_ops) vo[&x] = &x;
	auto vis = [&](const ggml_tensor *t) -> VisOp * { if (!own_op(t)) return nullptr; auto it = vo.find(custom_params(t).userdata); return it == vo.end() ? nullptr : it->second; };
	auto is_view = [](const ggml_tensor *t) { return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE; };
	auto base = [&](ggml_tensor *t) { while (t && is_view(t) && t->src[0]) t = t->src[0]; return t; };
	std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> rd;   /* the nodes (not views) that read each node's bytes, through views */
	for (int k = 0; k < n; k++) {
		ggml_tensor *t = ggml_graph_node(gf, k);
		if (is_view(t)) continue;
		for (int j = 0; j < GGML_MAX_SRC; j++) if (t->src[j]) { auto &v = rd[base(t->src[j])]; if (v.empty() || v.back() != t) v.push_back(t); }
	}
	for (int k = 0; k < n; k++) {
		ggml_tensor *t = ggml_graph_node(gf, k);
		if ((t->op != GGML_OP_ROPE && t->op != GGML_OP_ROPE_BACK) || t->type != GGML_TYPE_F32 || !t->src[0] || t->src[0]->type != GGML_TYPE_F32 || !t->src[1]
			|| t->src[1]->type != GGML_TYPE_I32 || (t->src[2] && t->src[2]->type != GGML_TYPE_F32) || t->src[3] || !ggml_is_contiguous(t) || t->src[0]->nb[0] != 4) continue;
		const int32_t *ip = (const int32_t *)t->op_params;
		float fp[6];
		memcpy(fp, ip + 5, sizeof fp);   /* (freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow) */
		const int mode = ip[2];
		if ((mode != 0 && mode != GGML_ROPE_TYPE_NEOX) || ip[15] != 0 || fp[1] != 1.0f || fp[2] != 0.0f || t->ne[0] % 2 || ip[1] <= 0 || ip[1] > t->ne[0]) continue;
		const bool fwd = t->op == GGML_OP_ROPE;
		ggml_tensor *x = t->src[0], *w = base(x), *x16 = nullptr;
		bool cast_reader = false;
		if (fwd) for (ggml_tensor *r : rd[t]) { VisOp *ro = vis(r); cast_reader = cast_reader || (ro && ro->kind == VIS_TO_BF16 && !ro->filled && ro->group.empty() && r->src[0] == t); }
		else if (VisOp *wo = vis(w); wo && wo->kind == VIS_TO_F32 && !wo->filled && !(w->flags & GGML_TENSOR_FLAG_OUTPUT) && w->src[0] && w->src[0]->type == GGML_TYPE_BF16
		         && ggml_is_contiguous(w->src[0]) && ggml_nelements(w->src[0]) == ggml_nelements(w) && ggml_is_contiguous(w) && rd[w].size() == 1 && rd[w][0] == t
		         && (x == w || x->view_src == w)) {
			x16 = w->src[0];   /* (dy's BFloat16, read through x's view of the widening: the same elements) */
			wo->filled = true;
		}
		if (!cast_reader && !x16) continue;
		VisOp op;
		op.kind = VIS_ROPE; op.N = ggml_nrows(t);
		op.rope_dims = ip[1]; op.rope_neox = mode == GGML_ROPE_TYPE_NEOX; op.rope_fwd = fwd; op.rope_base = fp[0]; op.rope_attn = fp[3];
		op.rope_io16 = x16 ? 1 : 0;
		op.rope_ff = t->src[2] != nullptr;
		for (int d = 1; d < 4; d++) op.rope_sx[d - 1] = (int64_t)(x->nb[d] / 4);
		op.rope_xoff = x16 && x != w ? (int64_t)(x->view_offs / 4) : 0;
		pl->vis_ops.push_back(op);
		ggml_custom_op_params cp;
		cp.fun = own_op_cpu; cp.n_tasks = 1; cp.userdata = &pl->vis_ops.back();
		ggml_tensor *pos = t->src[1], *ff = t->src[2];
		t->op = GGML_OP_CUSTOM;
		memset(t->op_params, 0, sizeof t->op_params);
		memcpy(t->op_params, &cp, sizeof cp);
		for (int j = 0; j < GGML_MAX_SRC; j++) t->src[j] = nullptr;
		t->src[0] = x16 ? x16 : x; t->src[1] = pos; t->src[2] = ff;
		pl->own_ops = true;
	}
#else
	(void)pl;
#endif
}
/* (compiler 4) the copies of views left in the graph (ggml_cont's, that no reader took as a view: a permute of a model's heads, [D, heads,
 * rows] of [D, rows, heads]) whose rows are contiguous, Float32 or 16-bit, made the plugin's (vis_view_copy: 16 bytes a load) in place of
 * ggml's element-by-element copy (84 a step of the chess model's at 12 heads, 5.2 ms). After the translation: the passes that read a copy as
 * the view it copied (uncopied(), heads_split(), cont_transposed()) have seen ggml's node */
static void own_view_copies(Plan *pl)
{
#ifdef SKEIN_GGML_CUDA_KERNELS
	ggml_cgraph *gf = pl->gf;
	const int n = gf ? ggml_graph_n_nodes(gf) : 0;
	for (int k = 0; k < n; k++) {
		ggml_tensor *t = ggml_graph_node(gf, k), *v = t->src[0];
		if (t->op != GGML_OP_CONT || !v || v->type != t->type || !ggml_is_contiguous(t) || t->view_src) continue;
		const size_t es = ggml_type_size(t->type);
		if (!(t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F16) || v->nb[0] != es || !v->view_src) continue;
		ggml_tensor *x = v;   /* (the node whose bytes v views: cont_transposed()'s rule, not the root) */
		while (x->op == GGML_OP_VIEW || x->op == GGML_OP_RESHAPE || x->op == GGML_OP_PERMUTE || x->op == GGML_OP_TRANSPOSE) x = x->src[0];
		if (x == v || x->type != v->type || !ggml_is_contiguous(x) || v->view_src != (x->view_src ? x->view_src : x) || v->view_offs < x->view_offs
			|| (v->view_offs - x->view_offs) % es) continue;
		bool ok = true;
		for (int d = 1; d < 4; d++) ok = ok && v->nb[d] % es == 0;
		size_t last = (v->view_offs - x->view_offs) + es * (size_t)(v->ne[0] - 1);
		for (int d = 1; d < 4; d++) last += v->nb[d] * (size_t)(v->ne[d] - 1);
		if (!ok || last + es > ggml_nbytes(x) || ggml_nelements(v) >= (int64_t)UINT32_MAX * 256) continue;
		VisOp op;
		op.kind = VIS_VIEW_COPY; op.vc_es = (int)es; op.vc_off = (int64_t)((v->view_offs - x->view_offs) / es);
		for (int d = 0; d < 4; d++) op.vc_ne[d] = v->ne[d];
		for (int d = 1; d < 4; d++) op.vc_s[d - 1] = (int64_t)(v->nb[d] / es);
		pl->vis_ops.push_back(op);
		ggml_custom_op_params cp;
		cp.fun = own_op_cpu; cp.n_tasks = 1; cp.userdata = &pl->vis_ops.back();
		t->op = GGML_OP_CUSTOM;
		memset(t->op_params, 0, sizeof t->op_params);
		memcpy(t->op_params, &cp, sizeof cp);
		/* (the sources that only order it are kept: fuse_bf16_casts() orders a reader of a copy another node writes after that node; without it
		 * a copy of a view of rope's BFloat16 ran before the rope wrote it, BFloat16 rms_norm then rope: narrow_grad_kernels.phpt) */
		std::vector<ggml_tensor *> ord;
		auto oi = pl->order_src.find(t);
		for (int j = 0; j < GGML_MAX_SRC; j++) if (t->src[j] && oi != pl->order_src.end() && (oi->second >> j & 1u)) ord.push_back(t->src[j]);
		for (int j = 0; j < GGML_MAX_SRC; j++) t->src[j] = nullptr;
		t->src[0] = x;
		if (oi != pl->order_src.end()) oi->second = 0;
		for (size_t i = 0; i < ord.size() && i + 1 < GGML_MAX_SRC; i++) { t->src[i + 1] = ord[i]; pl->order_src[t] |= 1u << (i + 1); }
		pl->own_ops = true;
		pl->view_copies_own++;
	}
#else
	(void)pl;
#endif
}
static void fuse_matmul_adds(Plan *pl)
{
	ggml_cgraph *gf = pl->gf;
	const int n = ggml_graph_n_nodes(gf);
	std::unordered_map<const void *, VisOp *> vo;
	for (VisOp &x : pl->vis_ops) vo[&x] = &x;
	auto vis = [&](const ggml_tensor *t) -> VisOp * { if (!own_op(t)) return nullptr; auto it = vo.find(custom_params(t).userdata); return it == vo.end() ? nullptr : it->second; };
	std::unordered_map<const ggml_tensor *, int> readers;   /* the nodes that read each tensor */
	for (int k = 0; k < n; k++) {
		ggml_tensor *t = ggml_graph_node(gf, k);
		for (int j = 0; j < GGML_MAX_SRC; j++) if (t->src[j]) readers[t->src[j]]++;
	}
	auto free_slot = [](const ggml_tensor *t) { int j = GGML_MAX_SRC - 1; while (j >= 0 && !t->src[j]) j--; return j + 1 < GGML_MAX_SRC ? j + 1 : -1; };
	bool changed = false;
	for (int k = 0; k < n; k++) {
		ggml_tensor *a = ggml_graph_node(gf, k);
		if (a->op != GGML_OP_ADD || a->type != GGML_TYPE_F32 || a->view_src || !ggml_is_contiguous(a)) continue;
		for (int side = 0; side < 2; side++) {
			ggml_tensor *pv = a->src[side], *q = a->src[1 - side], *m = pv;
			bool alone = true;   /* the product read by the add only (through its reshapes) */
			while (m && m->op == GGML_OP_RESHAPE && m->src[0]) { alone = alone && readers[m] == 1 && !(m->flags & GGML_TENSOR_FLAG_OUTPUT); m = m->src[0]; }
			VisOp *mo = m ? vis(m) : nullptr;
			if (!mo || mo->kind != VIS_MATMUL || mo->out16 || mo->mm_bias || mo->mm_acc || mo->mm_batch > 1 || m->type != GGML_TYPE_F32) continue;
			if (!alone || readers[m] != 1 || (m->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_nelements(m) != ggml_nelements(a) || !ggml_is_contiguous(pv)) continue;
			if (!q || q->type != GGML_TYPE_F32 || !ggml_is_contiguous(q) || free_slot(m) < 0) continue;
			const bool bias = q->ne[0] == mo->O && ggml_nelements(q) == mo->O && a->ne[0] == mo->O;
			const bool acc = ggml_are_same_shape(q, a);
			if (!bias && !acc) continue;
			const int js = free_slot(m);
			m->src[js] = q;
			(bias ? mo->mm_bias : mo->mm_acc) = js;
			/* the add: a view of the product's bytes */
			a->op = GGML_OP_VIEW;
			a->src[0] = m; a->src[1] = nullptr;
			a->view_src = m; a->view_offs = 0;
			memset(a->op_params, 0, sizeof a->op_params);
			pl->matmul_adds++;
			changed = true;
			break;
		}
	}
	if (!changed) return;
	std::vector<ggml_tensor *> order;
	std::unordered_set<const ggml_tensor *> in, done;
	for (int k = 0; k < n; k++) in.insert(ggml_graph_node(gf, k));
	std::function<void(ggml_tensor *)> put = [&](ggml_tensor *t) {
		if (!in.count(t) || done.count(t)) return;
		done.insert(t);
		for (int j = 0; j < GGML_MAX_SRC; j++) if (t->src[j]) put(t->src[j]);
		order.push_back(t);
	};
	for (int k = 0; k < n; k++) put(ggml_graph_node(gf, k));
	for (int k = 0; k < n; k++) gf->nodes[k] = order[k];
}

static void fuse_bf16_casts(Plan *pl)
{
	ggml_cgraph *gf = pl->gf;
	const int n = ggml_graph_n_nodes(gf);
	std::unordered_map<const void *, VisOp *> vo;
	for (VisOp &x : pl->vis_ops) vo[&x] = &x;
	auto vis = [&](const ggml_tensor *t) -> VisOp * { if (!own_op(t)) return nullptr; auto it = vo.find(custom_params(t).userdata); return it == vo.end() ? nullptr : it->second; };
	auto is_view = [](const ggml_tensor *t) { return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE; };
	auto base = [&](ggml_tensor *t) { while (t && is_view(t) && t->src[0]) t = t->src[0]; return t; };
	std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> rd;   /* the nodes (not views) that read each node's bytes, through views */
	for (int k = 0; k < n; k++) {
		ggml_tensor *t = ggml_graph_node(gf, k);
		if (is_view(t)) continue;
		for (int j = 0; j < GGML_MAX_SRC; j++) if (t->src[j]) { auto &v = rd[base(t->src[j])]; if (v.empty() || v.back() != t) v.push_back(t); }
	}
	auto whole = [](const ggml_tensor *k, const ggml_tensor *p) {   /* k is all of p's bytes in p's order */
		return ggml_is_contiguous(k) && ggml_nelements(k) == ggml_nelements(p) && (k == p || (k->view_src == p && k->view_offs == 0));
	};
	auto same = [](const ggml_tensor *a, const ggml_tensor *b) {   /* the same bytes in the same order: a part of a result of several (attention_grad's dq, dk, dv) too */
		return ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_nelements(a) == ggml_nelements(b) && a->type == b->type
			&& (a->view_src ? a->view_src : a) == (b->view_src ? b->view_src : b) && (a->view_src ? a->view_offs : 0) == (b->view_src ? b->view_offs : 0);
	};
	auto free_slot = [](const ggml_tensor *t) { int j = GGML_MAX_SRC - 1; while (j >= 0 && !t->src[j]) j--; return j + 1 < GGML_MAX_SRC ? j + 1 : -1; };
	bool changed = false;
	for (int k = 0; k < n; k++) {
		ggml_tensor *c = ggml_graph_node(gf, k);
		VisOp *co = vis(c);
		if (!co || co->kind != VIS_TO_BF16 || co->filled || (c->flags & GGML_TENSOR_FLAG_OUTPUT) || !c->src[0]) continue;
		ggml_tensor *kv = c->src[0], *p = base(kv);
		if (!ggml_is_contiguous(kv) || kv->type != GGML_TYPE_F32) continue;
		ggml_tensor *w = nullptr;
		VisOp *wo = nullptr;
		for (ggml_tensor *r : rd[p]) {   /* a column sum of the value as it lies */
			VisOp *ro = vis(r);
			if (ro && ro->kind == VIS_COLSUM && !ro->y16_src && r->src[0] && same(r->src[0], kv)) { w = r; wo = ro; break; }
		}
		bool only = false;
		if (!w) {   /* its producer */
			VisOp *po = vis(p);
			/* (compiler 4) cross_entropy's gradient: its N V values, the start of its result (dy / the count follows) */
			const bool ce = po && po->kind == VIS_CROSS_ENTROPY_GRAD && ggml_is_contiguous(kv) && kv->view_src == p && kv->view_offs == 0 && ggml_nelements(kv) == po->N * po->ce_V;
			if (!po || !((po->kind == VIS_LAYER_NORM && po->D <= 1280) || (po->kind == VIS_SOFTMAX && !(po->io16 & 4)) || ce || po->kind == VIS_ROPE) || po->y16_src || !(ce || whole(kv, p))) continue;   /* (softmax, rope: compiler 4) */
			w = p; wo = po;
			only = !(p->flags & GGML_TENSOR_FLAG_OUTPUT);
			for (ggml_tensor *r : rd[p]) only = only && r == c;
		}
		std::vector<ggml_tensor *> readers = rd[c];
		bool room = free_slot(w) >= 0;
		for (ggml_tensor *r : readers) room = room && (r == w || free_slot(r) >= 0);
		if (!room) continue;
		const int ws = free_slot(w);
		w->src[ws] = c;
		wo->y16_src = ws;
		wo->y16_only = only;
		for (ggml_tensor *r : readers) if (r != w) { const int rs = free_slot(r); r->src[rs] = w; pl->order_src[r] |= 1u << rs; }   /* (for ordering only: no operand) */
		c->src[0] = nullptr;
		co->filled = true;
		for (ggml_tensor *r : readers) rd[w].push_back(r);
		pl->casts_fused++;
		changed = true;
	}
	if (!changed) return;
	/* the nodes again in an order where each comes after its sources (the order they had, but for the new sources: a cast that now reads nothing
	 * is moved before its writer) */
	std::vector<ggml_tensor *> order;
	std::unordered_set<const ggml_tensor *> in, done;
	for (int k = 0; k < n; k++) in.insert(ggml_graph_node(gf, k));
	std::function<void(ggml_tensor *)> put = [&](ggml_tensor *t) {
		if (!in.count(t) || done.count(t)) return;
		done.insert(t);
		for (int j = 0; j < GGML_MAX_SRC; j++) if (t->src[j]) put(t->src[j]);
		order.push_back(t);
	};
	for (int k = 0; k < n; k++) put(ggml_graph_node(gf, k));
	for (int k = 0; k < n; k++) gf->nodes[k] = order[k];
}
/* (compiler 4) gelu_grad's pass in the prologue of the column sum of its result (a bias's gradient: Inductor fuses GeluBackward into that sum):
 * one pass over the value instead of a write and a read again, one launch less a layer. The column sum computes the value from gelu_grad's
 * operands as vis_gelu_grad does and writes it where the gelu_grad node's result lies (its other readers read it there, ordered after the sum),
 * then sums what it wrote: the same bytes and the same sums as the two passes */
static void fuse_gelu_colsum(Plan *pl)
{
	ggml_cgraph *gf = pl->gf;
	const int n = ggml_graph_n_nodes(gf);
	std::unordered_map<const void *, VisOp *> vo;
	for (VisOp &x : pl->vis_ops) vo[&x] = &x;
	auto vis = [&](const ggml_tensor *t) -> VisOp * { if (!own_op(t)) return nullptr; auto it = vo.find(custom_params(t).userdata); return it == vo.end() ? nullptr : it->second; };
	auto is_view = [](const ggml_tensor *t) { return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE; };
	auto base = [&](ggml_tensor *t) { while (t && is_view(t) && t->src[0]) t = t->src[0]; return t; };
	std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> rd;
	for (int k = 0; k < n; k++) {
		ggml_tensor *t = ggml_graph_node(gf, k);
		if (is_view(t)) continue;
		for (int j = 0; j < GGML_MAX_SRC; j++) if (t->src[j]) { auto &v = rd[base(t->src[j])]; if (v.empty() || v.back() != t) v.push_back(t); }
	}
	auto free_slot = [](const ggml_tensor *t, int after = 0) { int j = GGML_MAX_SRC - 1; while (j >= 0 && !t->src[j]) j--; j = std::max(j + 1, after); return j < GGML_MAX_SRC ? j : -1; };
	bool changed = false;
	for (int k = 0; k < n; k++) {
		ggml_tensor *c = ggml_graph_node(gf, k);
		VisOp *co = vis(c);
		if (!co || co->kind != VIS_COLSUM || co->filled || co->gg_dy || !c->src[0]) continue;
		ggml_tensor *kv = c->src[0], *G = base(kv);
		VisOp *go = vis(G);
		if (!go || go->kind != VIS_GELU_GRAD || go->filled || !G->src[0] || !G->src[1] || co->N * co->C != go->N) continue;
		if (!ggml_is_contiguous(kv) || kv->type != G->type || ggml_nelements(kv) != ggml_nelements(G) || (kv != G && (kv->view_src != G || kv->view_offs != 0))) continue;
		if (!ggml_is_contiguous(G->src[0]) || !ggml_is_contiguous(G->src[1])) continue;
		const int s1 = free_slot(c), s2 = s1 < 0 ? -1 : free_slot(c, s1 + 1);
		if (s2 < 0) continue;
		bool room = true;
		for (ggml_tensor *r : rd[G]) room = room && (r == c || free_slot(r) >= 0);
		if (!room) continue;
		c->src[s1] = G->src[0]; c->src[s2] = G->src[1];
		co->gg_dy = s1; co->gg_x = s2; co->gg_io16 = go->io16 & 3; co->gg_tanh = go->tanh_form;
		go->filled = true;
		for (ggml_tensor *r : rd[G]) if (r != c) { const int rs = free_slot(r); r->src[rs] = c; pl->order_src[r] |= 1u << rs; }   /* (for ordering only) */
		rd[c].insert(rd[c].end(), rd[G].begin(), rd[G].end());
		pl->gelu_colsums++;
		changed = true;
	}
	if (!changed) return;
	std::vector<ggml_tensor *> order;   /* (the nodes again in an order where each comes after its sources, as fuse_bf16_casts()) */
	std::unordered_set<const ggml_tensor *> in, done;
	for (int k = 0; k < n; k++) in.insert(ggml_graph_node(gf, k));
	std::function<void(ggml_tensor *)> put = [&](ggml_tensor *t) {
		if (!in.count(t) || done.count(t)) return;
		done.insert(t);
		for (int j = 0; j < GGML_MAX_SRC; j++) if (t->src[j]) put(t->src[j]);
		order.push_back(t);
	};
	for (int k = 0; k < n; k++) put(ggml_graph_node(gf, k));
	for (int k = 0; k < n; k++) gf->nodes[k] = order[k];
}
#endif

/* (compiler round 7) the results of a generated kernel of several results directly after their kernel's node, in their order (see
 * gen_holder_own): they read the kernel's node and its operands only, so that is an order of the graph wherever they were */
/* (compiler 4) the nodes of each multi-tensor group (VisOp::group) together, in the group's order, at the place of the latest of them: the last
 * runs the group's work, so each node's sources are made by then (a node only moves later), and no node outside the group reads what one of
 * it writes (group_adamw(), Tr::sumsq()). None allocates, so what a node reads is kept until the launch */
void group_together(Plan *pl, ggml_cgraph *gf)
{
#ifdef SKEIN_GGML_CUDA_KERNELS
	std::unordered_map<const ggml_tensor *, const VisOp *> member;   /* (each node of a group: its group's last VisOp) */
	for (const VisOp &x : pl->vis_ops) if (!x.group.empty()) for (const ggml_tensor *u : x.group) member[u] = &x;
	if (member.empty()) return;
	const int n = ggml_graph_n_nodes(gf);
	std::unordered_map<const VisOp *, int> left;   /* (a group's nodes not yet seen) */
	for (auto &kv : member) left[kv.second]++;
	/* (a node after a member that reads what the member writes, its result's memory or the moments' (a conversion of the new weights):
	 * after the group's launch, as it was after the member) */
	auto base = [](const ggml_tensor *t) { while (t && t->view_src) t = t->view_src; return t; };
	std::unordered_map<const ggml_tensor *, const VisOp *> writes;   /* (the memory a seen member writes, until its group is placed) */
	std::vector<ggml_tensor *> order, later;
	order.reserve((size_t)n);
	auto waits = [&](const ggml_tensor *t) {
		for (int j = 0; j < GGML_MAX_SRC; j++) if (t->src[j]) { if (writes.count(base(t->src[j]))) return true; for (ggml_tensor *l : later) if (l == t->src[j]) return true; }
		return false;
	};
	for (int k = 0; k < n; k++) {
		ggml_tensor *t = ggml_graph_node(gf, k);
		auto it = member.find(t);
		if (it == member.end()) { (waits(t) ? later : order).push_back(t); continue; }
		if (it->second->kind == VIS_ADAMW) for (int j : { 0, 2, 3 }) if (t->src[j]) writes[base(t->src[j])] = it->second;   /* (VIS_SUMSQ: T alone) */
		writes[base(t)] = it->second;
		if (--left[it->second] != 0) continue;
		for (ggml_tensor *u : it->second->group) order.push_back(u);
		for (auto w = writes.begin(); w != writes.end();) w = w->second == it->second ? writes.erase(w) : std::next(w);
		std::vector<ggml_tensor *> still;
		for (ggml_tensor *l : later) {
			bool w = false;
			for (int j = 0; j < GGML_MAX_SRC && !w; j++) if (l->src[j]) { if (writes.count(base(l->src[j]))) w = true; for (ggml_tensor *x : still) if (x == l->src[j]) w = true; }
			(w ? still : order).push_back(l);
		}
		later.swap(still);
	}
	order.insert(order.end(), later.begin(), later.end());
	if ((int)order.size() != n) return;   /* (a group's node not in this graph: keep the order) */
	for (int k = 0; k < n; k++) gf->nodes[k] = order[(size_t)k];
#else
	(void)pl; (void)gf;
#endif
}

void gen_results_adjacent(Plan *pl, ggml_cgraph *gf)
{
	if (pl->gen_results.empty()) return;
	const int n = ggml_graph_n_nodes(gf);
	std::unordered_set<const ggml_tensor *> later, in_graph;
	for (int k = 0; k < n; k++) in_graph.insert(ggml_graph_node(gf, k));
	for (auto &kv : pl->gen_results) if (in_graph.count(kv.first)) for (ggml_tensor *r : kv.second) if (in_graph.count(r)) later.insert(r);
	std::vector<ggml_tensor *> order;
	order.reserve((size_t)n);
	for (int k = 0; k < n; k++) {
		ggml_tensor *t = ggml_graph_node(gf, k);
		if (later.count(t)) continue;
		order.push_back(t);
		auto it = pl->gen_results.find(t);
		if (it != pl->gen_results.end()) for (ggml_tensor *r : it->second) if (later.count(r)) order.push_back(r);
	}
	if ((int)order.size() == n) for (int k = 0; k < n; k++) gf->nodes[k] = order[(size_t)k];
}

/* the own nodes of a graph as early as their operands allow, each with the views it reads: own nodes that read the same values (a layer's gate and
 * up products, its q, k and v) come together, and ggml computes the graph in fewer parts (compute_own_ops). The other nodes keep their order */
void group_own_ops(ggml_cgraph *gf)
{
	const int n = ggml_graph_n_nodes(gf);
	std::unordered_map<const ggml_tensor *, int> at;
	at.reserve((size_t)n);
	for (int k = 0; k < n; k++) at[ggml_graph_node(gf, k)] = k;
	std::vector<char> done((size_t)n, 0);
	std::vector<ggml_tensor *> order;
	order.reserve((size_t)n);
	std::vector<int> own, own_of((size_t)n, -1);
	for (int k = 0; k < n; k++) if (own_op(ggml_graph_node(gf, k))) { own_of[(size_t)k] = (int)own.size(); own.push_back(k); }
	/* whether node k can be emitted now, pulling the not yet emitted views it reads (into pull, sources first) */
	std::function<bool(int, std::vector<int> &)> ready = [&](int k, std::vector<int> &pull) {
		ggml_tensor *t = ggml_graph_node(gf, k);
		for (int j = 0; j < GGML_MAX_SRC; j++) {
			auto it = t->src[j] ? at.find(t->src[j]) : at.end();
			if (it == at.end() || done[(size_t)it->second]) continue;
			if (!no_op(t->src[j]) || !ready(it->second, pull)) return false;
		}
		if (std::find(pull.begin(), pull.end(), k) == pull.end()) pull.push_back(k);
		return true;
	};
	/* (ternary round 12, issue #7) ready() asked of every own node after every node emitted was 190 ms of the 27B's compile (two calls a plan: a
	 * new prompt length's plan took 0.47 s). Each own node now counts the nodes it waits for (those it reads that compute, through the views it
	 * reads); one is asked when its count is 0. Nodes are emitted in an order where a node's sources come first, so a view already emitted has
	 * its sources emitted: the same nodes ready() waits for, and the same order as before */
	std::vector<int> waits(own.size(), 0);
	std::vector<std::vector<int>> waiting((size_t)n);   /* per node, the own nodes (their index in own) that wait for it */
	for (size_t q = 0; q < own.size(); q++) {
		std::vector<int> todo = { own[q] };
		std::unordered_set<int> seen;
		while (!todo.empty()) {
			const ggml_tensor *t = ggml_graph_node(gf, todo.back());
			todo.pop_back();
			for (int j = 0; j < GGML_MAX_SRC; j++) {
				auto it = t->src[j] ? at.find(t->src[j]) : at.end();
				if (it == at.end() || !seen.insert(it->second).second) continue;
				if (no_op(t->src[j])) todo.push_back(it->second);
				else { waits[q]++; waiting[(size_t)it->second].push_back((int)q); }
			}
		}
	}
	std::set<int> can;   /* the own nodes (index in own) that wait for nothing and are not emitted yet */
	for (size_t q = 0; q < own.size(); q++) if (!waits[q]) can.insert((int)q);
	auto emit = [&](int k) {
		done[(size_t)k] = 1;
		order.push_back(ggml_graph_node(gf, k));
		if (own_of[(size_t)k] >= 0) can.erase(own_of[(size_t)k]);
		for (int q : waiting[(size_t)k]) if (!--waits[(size_t)q]) can.insert(q);
	};
	for (int k = 0; k < n; k++) {
		if (done[(size_t)k]) continue;
		emit(k);
		for (int cur = -1;;) {   /* the own nodes this made ready, in their order */
			auto it = can.upper_bound(cur);
			if (it == can.end()) break;
			cur = *it;
			std::vector<int> pull;
			if (ready(own[(size_t)cur], pull)) for (int j : pull) if (!done[(size_t)j]) emit(j);
		}
	}
	for (int k = 0; k < n; k++) gf->nodes[k] = order[(size_t)k];
}

/* the graph of a plan with nodes of the plugin's own (own_op): the parts between them computed by ggml, each own node launched on the backend's
 * stream in its place, nothing waited for until the end (ggml-cuda keeps a CUDA graph per part: they are keyed by their first node). A part of
 * views alone computes nothing: not given to ggml */
[[maybe_unused]] bool g_no_run_graphs = false;   /* (round 91) SKEIN_GGML_RUN_GRAPHS=0: no plan's run captured whole (not even a plan with own nodes, option run_graph) */
[[maybe_unused]] bool g_run_graphs = false;   /* (round 88) SKEIN_GGML_RUN_GRAPHS=1 at the plugin's start: ggml-cuda runs as one CUDA graph a run (run_graph.cu), ggml's own off */

/* the key of a run's CUDA graph: every field of every node and of every leaf a node reads (the type, buffer, shape, strides, operation and its parameters,
 * flags, sources, view and data pointers: all of ggml_tensor but its name and the backend's `extra`), so that nothing a run changes in the graph can be
 * missed: a replay is the same kernels on the same memory with the same sizes. A tensor's fields are summed, each times a constant of its own (no
 * chain between them: a tensor's 32 words take some 30 cycles), and the sums go into four chains side by side, each step a bijection of its chain
 * (a changed tensor changes the key unless its fields' sum is unchanged: two fields changing so that their sum stays has the chance of 2^-64 of the
 * constants). Fields one by one in a chain of three operations each took 240 us for a step of 1800 nodes on the host's path between two steps */

[[maybe_unused]] uint64_t run_key(const ggml_cgraph *gf)
{
	constexpr int W = 4 + 2 * GGML_MAX_DIMS + GGML_MAX_OP_PARAMS / 8 + GGML_MAX_SRC + 3;   /* (type and op, flags, buffer, ne, nb, op_params, src, view_src, view_offs, data) */
	struct Consts { uint64_t c[W]; constexpr Consts() : c() { uint64_t x = 0x9e3779b97f4a7c15ull; for (int q = 0; q < W; q++) { x += 0x9e3779b97f4a7c15ull; uint64_t z = x; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; c[q] = (z ^ (z >> 31)) | 1; } } };
	static constexpr Consts C;
	uint64_t h[4] = { 1469598103934665603ull, 0x9e3779b97f4a7c15ull, 0xc2b2ae3d27d4eb4full, 0x165667b19e3779f9ull };
	static const uint64_t K[4] = { 0x9e3779b97f4a7c15ull, 0xc2b2ae3d27d4eb4full, 0x165667b19e3779f9ull, 0xd6e8feb86659fd93ull };
	int lane = 0;
	auto fold = [&](const ggml_tensor *t) {
		int n = 0;
		uint64_t s = 0;
		s += ((uint64_t)(uint32_t)t->type | (uint64_t)(uint32_t)t->op << 32) * C.c[n++];
		s += (uint64_t)(uint32_t)t->flags * C.c[n++];
		s += (uint64_t)(uintptr_t)t->buffer * C.c[n++];
		for (int a = 0; a < GGML_MAX_DIMS; a++) s += (uint64_t)t->ne[a] * C.c[n++];
		for (int a = 0; a < GGML_MAX_DIMS; a++) s += (uint64_t)t->nb[a] * C.c[n++];
		static_assert(GGML_MAX_OP_PARAMS % 8 == 0, "op_params in whole words");
		uint64_t op[GGML_MAX_OP_PARAMS / 8];   /* (copied: op_params is an int32_t array, a misaligned read as uint64_t; widen round 4, UBSan) */
		memcpy(op, t->op_params, sizeof op);
		for (size_t q = 0; q < GGML_MAX_OP_PARAMS / 8; q++) s += op[q] * C.c[n++];
		for (int j = 0; j < GGML_MAX_SRC; j++) s += (uint64_t)(uintptr_t)t->src[j] * C.c[n++];
		s += (uint64_t)(uintptr_t)t->view_src * C.c[n++];
		s += (uint64_t)t->view_offs * C.c[n++];
		s += (uint64_t)(uintptr_t)t->data * C.c[n++];
		h[lane] = (h[lane] ^ s) * K[lane];
		lane = (lane + 1) & 3;
	};
	const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(gf));
	h[0] ^= (uint64_t)n;
	/* (the tensors are scattered in memory, a structure of 336 bytes each: a run of 1800 nodes waited for some 5000 of them in turn. The lines of a node
	 * eight ahead, and of the sources of the node four ahead, are asked for before they are read: many loads in flight at once) */
	auto prefetch = [](const ggml_tensor *t) { const char *q = (const char *)t; for (size_t l = 0; l < sizeof(ggml_tensor) - 72; l += 64) __builtin_prefetch(q + l); };
	for (int k = 0; k < n; k++) {
		const ggml_tensor *t = ggml_graph_node(const_cast<ggml_cgraph *>(gf), k);
		if (k + 8 < n) prefetch(ggml_graph_node(const_cast<ggml_cgraph *>(gf), k + 8));
		if (k + 4 < n) { const ggml_tensor *u = ggml_graph_node(const_cast<ggml_cgraph *>(gf), k + 4); for (int j = 0; j < GGML_MAX_SRC; j++) if (u->src[j]) prefetch(u->src[j]); }
		fold(t);
		for (int j = 0; j < GGML_MAX_SRC; j++) if (t->src[j] && t->src[j]->op == GGML_OP_NONE) fold(t->src[j]);   /* (a leaf is not a node of the graph: its own fields too) */
	}
	uint64_t r = 0x9e3779b97f4a7c15ull;
	for (int a = 0; a < 4; a++) { r ^= h[a]; r *= 1099511628211ull; r ^= r >> 29; }
	return r ? r : 1;
}

#ifdef SKEIN_GGML_CUDA_KERNELS
/* whether a plan's runs can be captured: no operation that synchronizes or reads on the host inside the run (ggml-cuda's MUL_MAT_ID by its own
 * rule; the plugin's host operations: philox's scalars, the scatters') */
bool run_capturable(Plan *pl)
{
	const int n = ggml_graph_n_nodes(pl->gf), dev = skein_backend_device(pl->be);
	for (int k = 0; k < n; k++) {
		const ggml_tensor *t = ggml_graph_node(pl->gf, k);
		if (t->op == GGML_OP_MUL_MAT_ID && !skein_mmid_capturable(t, dev)) return false;
		if (own_op(t)) {
			const void *u = custom_params(t).userdata;
			if (u == &philox_own || u == &scatter_add_own || u == &scatter_max_own || u == &scatter_min_own) return false;
		}
	}
	return true;
}
#endif

/* (archs round 11) a part of the graph computed by ggml; with SKEIN_GGML_OP_TIMES node by node, each waited for, its time added to the plan's op_times
 * (a node's launch and wait included: a rank of what the nodes cost, not their sum) */
ggml_status compute_part(Plan *pl, ggml_cgraph *part)
{
	if (!pl->op_prof) return ggml_backend_graph_compute_async(pl->be, part);
	for (int i = 0; i < part->n_nodes; i++) {
		ggml_tensor *t = part->nodes[i];
		if (no_op(t)) continue;
		ggml_cgraph one = graph_view(part, i, i + 1);
		ggml_backend_synchronize(pl->be);
		auto t0 = std::chrono::steady_clock::now();
		ggml_status st = ggml_backend_graph_compute_async(pl->be, &one);
		ggml_backend_synchronize(pl->be);
		auto it = pl->step_of.find(t);
		auto &e = pl->op_times[(it == pl->step_of.end() ? std::string("?") : it->second) + " > " + ggml_op_desc(t) + " " + ggml_type_name(t->type)];
		e.first++; e.second += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
		if (st != GGML_STATUS_SUCCESS) return st;
	}
	return GGML_STATUS_SUCCESS;
}

/* (ternary round 11, issue #6) the device memory a CUDA graph of the plan's run takes to make (cudaGraphInstantiate and its upload). Measured on the
 * 3090 (SKEIN_GGML_TRACE's "ggml run graph" line, Qwen3.8-27B AWQ decode steps): 8 MiB for 4,221 nodes, 12 MiB for 4,715 (2.0 to 2.7 KB a node, in
 * the driver's 2 MiB pieces); counted as 3 KiB a node and 2 MiB more. The run graphs a device holds stay within GRAPH_BUDGET (graph_make_room()),
 * inside the memory the placement keeps on a CUDA device for its backend's own use (place/profile.c's workspace, 544 MiB); and none is made without
 * that much free on the device (graph_room()), ggml's own graphs of a plan's parts the same */
constexpr uint64_t GRAPH_NODE_BYTES = 3072, GRAPH_BASE_BYTES = 2u << 20, GRAPH_BUDGET = 256u << 20;
uint64_t graph_bytes(const Plan *pl) { return pl->gf ? GRAPH_BASE_BYTES + GRAPH_NODE_BYTES * (uint64_t)ggml_graph_n_nodes(pl->gf) : 0; }
uint64_t graph_held(const Plan *pl) { return (uint64_t)pl->rg_exec.size() * graph_bytes(pl); }
/* (compiler 4) the plan's run graphs off for good: the graphs it made are let go. Kept, they held their memory and counted against the device's
 * budget (graph_held()), so that graph_make_room() let go of other plans' graphs for graphs never launched again */
[[maybe_unused]] void rg_off(Plan *pl)
{
	pl->rg_ok = 0;
#ifdef SKEIN_GGML_CUDA_KERNELS
	for (void *x : pl->rg_exec) if (x) skein_graph_free(x);
#endif
	pl->rg_exec.clear(); pl->rg_key.clear(); pl->rg_used.clear();
}
/* whether the device has the free memory to make a graph of the plan's run now */
[[maybe_unused]] bool graph_room(Plan *pl)
{
	size_t fr = 0, tot = 0;
	ggml_backend_dev_memory(devs[pl->dev].dev, &fr, &tot);
	if (pl->graph_test > 0) fr = std::min<size_t>(fr, (size_t)pl->graph_test);
	return fr >= graph_bytes(pl);
}
std::mutex graph_mu;
std::set<Plan *> graph_plans;   /* the plans that hold or held a run graph (graph_mu) */
std::atomic<uint64_t> graph_clock{0};
[[maybe_unused]] void graph_plan_gone(Plan *pl) { std::lock_guard<std::mutex> lk(graph_mu); graph_plans.erase(pl); }
/* room within the device's graph budget for one more graph of pl: the graphs of the plans on its device that ran least recently are let go (made
 * again when they run again) until it fits; false when it cannot (pl's own are the budget). The device's lock is held: no plan of the device runs */
[[maybe_unused]] bool graph_make_room(Plan *pl)
{
	std::lock_guard<std::mutex> lk(graph_mu);
	const uint64_t budget = pl->graph_budget ? pl->graph_budget : GRAPH_BUDGET, need = pl->rg_exec.size() >= pl->rg_cap ? 0 : graph_bytes(pl);   /* (all made: one is replaced) */
	for (;;) {
		uint64_t held = 0;
		Plan *old = nullptr;
		for (Plan *o : graph_plans) {
			if (o->dev != pl->dev) continue;
			held += graph_held(o);
			if (o != pl && graph_held(o) && (!old || o->rg_stamp < old->rg_stamp)) old = o;
		}
		if (held + need <= budget) { graph_plans.insert(pl); return true; }
		if (!old) return false;
#ifdef SKEIN_GGML_CUDA_KERNELS   /* (a build without ggml-cuda holds no run graph: this loop is not reached) */
		for (void *x : old->rg_exec) skein_graph_free(x);
		old->rg_exec.clear(); old->rg_key.clear(); old->rg_used.clear();
#endif
		old->graph_lets++;
	}
}

ggml_status compute_own_ops(Plan *pl, bool capturing = false)   /* (capturing: inside a capture of the whole run, not waited for) */
{
	ggml_cgraph *gf = pl->gf;
	const int n = ggml_graph_n_nodes(gf);
	[[maybe_unused]] const ggml_tensor *awq_staged = nullptr;   /* (the activation whose staging the next awq_left products of it read: set by the first of a run of them) */
	[[maybe_unused]] int awq_left = 0;   /* (the own kernels': a build without them has none) */
#ifdef SKEIN_GGML_VULKAN_KERNELS
	struct VkBatch {   /* (vulkan round 1) the generated kernels launched since the last part: run before ggml computes anything, and when this ends */
		ggml_backend_t be;
		char err[300] = "";
		bool flush() { if (skein_genvk_flush(be, err, sizeof err)) { fprintf(stderr, "ggml plugin: %s\n", err); return false; } return true; }
		~VkBatch() { char e[300]; skein_genvk_flush(be, e, sizeof e); }
	} vkb{ pl->be };
#endif
	for (int k = 0, i0 = 0; k <= n; k++) {
		if (k < n && !own_op(ggml_graph_node(gf, k))) continue;
		bool work = false;
		for (int j = i0; j < k && !work; j++) work = !no_op(ggml_graph_node(gf, j));
		if (work) {
#ifdef SKEIN_GGML_VULKAN_KERNELS
			if (devs[pl->dev].vulkan && !vkb.flush()) return GGML_STATUS_FAILED;
#endif
			ggml_cgraph part = graph_view(gf, i0, k);
#ifdef SKEIN_GGML_CUDA_KERNELS
			if (!g_run_graphs && devs[pl->dev].cuda && ((pl->run_graph && !g_no_run_graphs) || pl->ggml_short || pl->rg_fails)) skein_ggml_graph_off(pl->be, part.nodes[0], pl->ggml_graphs_off || pl->ggml_short);
#endif
			auto p0 = std::chrono::steady_clock::now();
			ggml_status st = compute_part(pl, &part);
			pl->part_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - p0).count();
			pl->part_n++;
			if (st != GGML_STATUS_SUCCESS) return st;
		}
		i0 = k + 1;
		if (k == n) break;
		ggml_tensor *t = ggml_graph_node(gf, k), *x = t->src[0], *w = t->src[1];
		{   /* (tp round 3) a collective of a tensor-parallel group */
			const TpColl *tc = nullptr;
			for (const TpColl &c : pl->tp_colls) if ((const void *)&c == custom_params(t).userdata) tc = &c;
			if (tc) {
#ifdef SKEIN_GGML_CUDA_KERNELS
				TpShape sh = tp_shape(*tc, x);
				if (skein_tp_collective(pl->be, tc, &sh, (const float *)x->data, (float *)t->data) != 0) return GGML_STATUS_FAILED;
				continue;
#else
				return GGML_STATUS_FAILED;
#endif
			}
		}
		if (custom_params(t).userdata == &gen_holder_own) continue;   /* (compiler round 6) a result of a generated kernel: its kernel's node writes it */
		if (gen_kernel_op(custom_params(t).userdata)) {   /* (compiler round 1) a generated kernel */
			const GenKernel *gk = (const GenKernel *)custom_params(t).userdata;
			/* its results: the node itself, and (several) the nodes directly after it (Plan::gen_results; gen_results_adjacent()) */
			ggml_tensor *rts[32] = { t };
			const size_t nres = gk->row_elems.size();
			const int nops = pl->n_operands(t);   /* (not every source: fuse_bf16_casts() adds ones that only order) */
			if (nres < 1 || nres > 32 || nops + (int)nres != gk->nptrs) { fprintf(stderr, "ggml plugin: a generated kernel of %d operands and %zu results is launched with %d pointers\n", nops, nres, gk->nptrs); return GGML_STATUS_FAILED; }
			if (nres > 1) {
				auto gr = pl->gen_results.find(t);
				if (gr == pl->gen_results.end() || gr->second.size() != nres - 1 || k + (int)nres - 1 >= n) return GGML_STATUS_FAILED;
				for (size_t q = 1; q < nres; q++) {
					rts[q] = gr->second[q - 1];
					if (ggml_graph_node(gf, k + (int)q) != rts[q] || !rts[q]->data) {   /* (not laid out with the kernel's node: its memory may be another value's) */
						fprintf(stderr, "ggml plugin: a generated kernel's result %zu is not the node after its kernel's\n", q);
						return GGML_STATUS_FAILED;
					}
				}
			}
			[[maybe_unused]] int64_t rows = ggml_nelements(rts[0]) / gk->row_elems[0];   /* (a result holds rows * its elements a row: gen_kernel) */
			rows *= gk->sub_rows;   /* (the kernel's rows) */
			if (gk->vulkan && gk->rows_a_group > 1 && rows % gk->rows_a_group) { fprintf(stderr, "ggml plugin: a generated kernel of %d rows a group run for %lld rows on Vulkan (no rows parameter there)\n", gk->rows_a_group, (long long)rows); return GGML_STATUS_FAILED; }
			if (gk->vulkan) {   /* (vulkan round 1) its operands' and results' buffers' addresses, on ggml-vulkan's queue */
#ifdef SKEIN_GGML_VULKAN_KERNELS
				ggml_tensor *ts[GGML_MAX_SRC + 32];
				size_t offs[GGML_MAX_SRC + 32];
				int np = 0;
				for (int j = 0; j < nops; j++) { ts[np] = t->src[j]; offs[np++] = 0; }
				for (size_t q = 0; q < nres; q++) { ts[np] = rts[q]; offs[np++] = 0; }
				char err[300] = "";
				if (skein_genvk_launch(pl->be, gk->fn, (unsigned)((rows + gk->rows_a_group - 1) / gk->rows_a_group * gk->splits), ts, offs, np, err, sizeof err) != 0) { fprintf(stderr, "ggml plugin: %s\n", err); return GGML_STATUS_FAILED; }
				continue;
#else
				return GGML_STATUS_FAILED;
#endif
			}
#ifdef SKEIN_GGML_CUDA_KERNELS
			void *ptrs[GGML_MAX_SRC + 32];
			int np = 0;
			for (int j = 0; j < nops; j++) ptrs[np++] = t->src[j]->data;
			for (size_t q = 0; q < nres; q++) ptrs[np++] = rts[q]->data;
			int strides[GGML_MAX_SRC], ns = 0;   /* (compiler round 5) the row strides of the operands that take one: one row, the stride is not used */
			for (int j = 0; j < nops && (size_t)j < gk->row_stride.size(); j++) if (gk->row_stride[(size_t)j]) {
				int64_t rs = gen_row_stride(t->src[j], gk->row_stride[(size_t)j]);
				if (rs < 0 && ggml_is_contiguous(t->src[j])) rs = gk->row_stride[(size_t)j];   /* (a contiguous value of other axes: its rows follow each other) */
				if (rs < 0) return GGML_STATUS_FAILED;
				strides[ns++] = (int)rs;
			}
			if (gk->rows_a_group > 1) strides[ns++] = (int)rows;   /* (compiler 4: the rows, after the row strides: sk_rows) */
			if (skein_gen_launch(pl->be, gk->fn, (unsigned)((rows + gk->rows_a_group - 1) / gk->rows_a_group * gk->splits), (unsigned)gk->threads, ptrs, np, strides, ns) != 0) return GGML_STATUS_FAILED;
			continue;
#else
			return GGML_STATUS_FAILED;
#endif
		}
		if (custom_params(t).userdata == &scatter_rows_own || custom_params(t).userdata == &scatter_rows_zero_own) {
#ifdef SKEIN_GGML_CUDA_KERNELS
			if (skein_scatter_add_rows(pl->be, custom_params(t).userdata == &scatter_rows_zero_own ? nullptr : (const float *)x->data, (const float *)t->src[1]->data, (const int32_t *)t->src[2]->data, (float *)t->data, t->ne[0], t->ne[1], t->src[2]->ne[0]) != 0) return GGML_STATUS_FAILED;   /* (the result's shape: m's) */
			continue;
#else
			return GGML_STATUS_FAILED;
#endif
		}
		if (custom_params(t).userdata == &select_gt_own) {
#ifdef SKEIN_GGML_CUDA_KERNELS
			if (skein_select_gt(pl->be, (const float *)t->src[0]->data, (const float *)t->src[1]->data, (const float *)t->src[2]->data, (const float *)t->src[3]->data, (float *)t->data, t->ne[0],
			                    ggml_nelements(t->src[0]) == 1, ggml_nelements(t->src[1]) == 1, ggml_nelements(t->src[2]) == 1, ggml_nelements(t->src[3]) == 1) != 0) return GGML_STATUS_FAILED;
			continue;
#else
			return GGML_STATUS_FAILED;
#endif
		}
		if (custom_params(t).userdata == &select_own) {
#ifdef SKEIN_GGML_CUDA_KERNELS
			if (skein_select(pl->be, (const float *)t->src[0]->data, (const float *)t->src[1]->data, (const float *)t->src[2]->data, (float *)t->data, t->ne[0],
			                 ggml_nelements(t->src[0]) == 1, ggml_nelements(t->src[1]) == 1, ggml_nelements(t->src[2]) == 1) != 0) return GGML_STATUS_FAILED;
			continue;
#else
			return GGML_STATUS_FAILED;
#endif
		}
		if (custom_params(t).userdata == &tanh_own) {
#ifdef SKEIN_GGML_CUDA_KERNELS
			if (skein_tanh(pl->be, (const float *)t->src[0]->data, (float *)t->data, ggml_nelements(t)) != 0) return GGML_STATUS_FAILED;
			continue;
#else
			return GGML_STATUS_FAILED;
#endif
		}
		if (custom_params(t).userdata == &q8_round_own) {
#ifdef SKEIN_GGML_CUDA_KERNELS
			if (skein_q8_round(pl->be, (const float *)t->src[0]->data, (float *)t->data, ggml_nelements(t)) != 0) return GGML_STATUS_FAILED;
			continue;
#else
			return GGML_STATUS_FAILED;
#endif
		}
		if (custom_params(t).userdata == &gather_own) {
#ifdef SKEIN_GGML_CUDA_KERNELS
			if (skein_gather_rows(pl->be, (const float *)t->src[0]->data, (const int32_t *)t->src[1]->data, (float *)t->data, t->src[0]->ne[0], t->src[1]->ne[0], t->src[1]->ne[1]) != 0) return GGML_STATUS_FAILED;
			continue;
#else
			return GGML_STATUS_FAILED;
#endif
		}
		if (custom_params(t).userdata == &add_norm_own) {
#ifdef SKEIN_GGML_CUDA_KERNELS
			float eps; memcpy(&eps, (const char *)t->op_params + 56, 4);
			const int64_t H = t->ne[0], R = t->ne[1];
			if (skein_add_rms_norm(pl->be, (const float *)t->src[0]->data, (const float *)t->src[1]->data, t->src[2] ? (const float *)t->src[2]->data : nullptr, (float *)t->data, (float *)t->data + H * R, H, R, eps) != 0) return GGML_STATUS_FAILED;
			continue;
#else
			return GGML_STATUS_FAILED;
#endif
		}
		if (const void *ud = custom_params(t).userdata; ud == &quant_head_own[0] || ud == &quant_head_own[1]) {
#ifdef SKEIN_GGML_CUDA_KERNELS
			if (skein_qhead_argmax(pl->be, t->src[1]->data, t->src[2]->data, ud == &quant_head_own[1], (const float *)t->src[0]->data, (float *)t->data, t->src[0]->ne[0],
			                       t->src[2]->ne[1], t->ne[0], pl->quant_head_sigmas) != 0) return GGML_STATUS_FAILED;
			continue;
#else
			return GGML_STATUS_FAILED;
#endif
		}
		if (custom_params(t).userdata == &argmax_own_op) {
#ifdef SKEIN_GGML_CUDA_KERNELS
			if (skein_argmax(pl->be, (const float *)t->src[0]->data, (float *)t->data, t->src[0]->ne[0], t->ne[0]) != 0) return GGML_STATUS_FAILED;
			continue;
#else
			return GGML_STATUS_FAILED;
#endif
		}
		if (custom_params(t).userdata == &q2s_own) {
#ifdef SKEIN_GGML_CUDA_KERNELS
			if (skein_q2s_mul(pl->be, w->data, (const float *)x->data, (float *)t->data, x->ne[0], t->ne[0], t->ne[1]) != 0) return GGML_STATUS_FAILED;
			continue;
#else
			return GGML_STATUS_FAILED;
#endif
		}
		{
			const char *ud = (const char *)custom_params(t).userdata;
			if (ud >= &awq_own[0][0][0] && ud < &awq_own[0][0][0] + sizeof awq_own) {
#ifdef SKEIN_GGML_CUDA_KERNELS
				const int o = (int)(ud - &awq_own[0][0][0]);
				/* (round 93) the products of one activation that follow this one (only views between them: their outputs' memory is no other
				 * tensor's yet) stage it once: this one zeroes their outputs too, they skip the staging (awq.cu) */
				/* (each product reads its own view of the activation: the same memory, nothing computed between) */
				auto same_x = [&](const ggml_tensor *u) { return u->data == x->data && u->ne[0] == x->ne[0] && u->ne[1] == x->ne[1] && u->type == x->type; };
				const bool staged = awq_staged && same_x(awq_staged) && awq_left > 0;
				float *more_y[3]; int64_t more_n[3]; int more = 0;
				if (!staged)
					for (int j = k + 1; j < n && more < 3; j++) {
						const ggml_tensor *u = ggml_graph_node(gf, j);
						if (no_op(u)) continue;
						if (!own_op(u) || custom_params(u).userdata != (const void *)ud || !same_x(u->src[0])) break;
						more_y[more] = (float *)u->data; more_n[more] = u->ne[0]; more++;
					}
				if (staged) awq_left--;
				else { awq_staged = more ? x : nullptr; awq_left = more; }
				if (skein_awq_mul(pl->be, w->data, (const float *)x->data, (float *)t->data, x->ne[0], t->ne[0], t->ne[1], o / 10 != 0, (o / 2) % 5, o % 2 ? pl->awq_mmq_from : 0,
				                  staged, more_y, more_n, more) != 0) return GGML_STATUS_FAILED;
				continue;
#else
				return GGML_STATUS_FAILED;
#endif
			}
		}
		if (const void *ud = custom_params(t).userdata; !pl->vis_ops.empty()) {
			const VisOp *op = nullptr;
			for (const VisOp &x : pl->vis_ops) if ((const void *)&x == ud) op = &x;
			if (op) {
#ifdef SKEIN_GGML_CUDA_KERNELS
				if (skein_vision_run(pl->be, op, t) != 0) return GGML_STATUS_FAILED;
				continue;
#else
				return GGML_STATUS_FAILED;
#endif
			}
		}
		if (custom_params(t).userdata == &mv16_own) {
#ifdef SKEIN_GGML_CUDA_KERNELS
			if (skein_mv16(pl->be, w->data, (int)w->type, (const float *)x->data, (float *)t->data, x->ne[0], t->ne[0], t->ne[1]) != 0) return GGML_STATUS_FAILED;
			continue;
#else
			return GGML_STATUS_FAILED;
#endif
		}
		if (custom_params(t).userdata == &gemm_f16_own) {
#ifdef SKEIN_GGML_CUDA_KERNELS
			if (skein_gemm_f16(pl->be, w->data, (const float *)x->data, (float *)t->data, x->ne[0], t->ne[0], t->ne[1]) != 0) return GGML_STATUS_FAILED;
			continue;
#else
			return GGML_STATUS_FAILED;
#endif
		}
		if (const void *ud = custom_params(t).userdata; !pl->ad_ops.empty()) {
			const AdOp *op = nullptr;
			for (const AdOp &x : pl->ad_ops) if ((const void *)&x == ud) op = &x;
			if (op) {
#ifdef SKEIN_GGML_CUDA_KERNELS
				const int64_t B = t->ne[2];
				if (B == 0) continue;   /* (a member the pass does not use, LenView::prompts) */
				if (skein_attn_decode(pl->be, (const float *)t->src[0]->data, t->src[1]->data, t->src[2]->data, (const int32_t *)t->src[3]->data, (float *)t->data, (int)B, op->T,
				                      op->H, op->Hk, op->D, op->MAX, op->s_slot, op->s_pos, op->s_head, op->f16, op->scale, op->window) != 0) return GGML_STATUS_FAILED;
				continue;
#else
				return GGML_STATUS_FAILED;
#endif
			}
		}
		if (const void *ud = custom_params(t).userdata; ud == &conv_slots_own[0] || ud == &conv_slots_own[1]) {
#ifdef SKEIN_GGML_CUDA_KERNELS
			const ggml_tensor *sts = t->src[4];   /* (compiler 4, item 1+4: a flat token batch's starts; its sequences the slots', its tokens x's rows) */
			if (skein_conv_slots(pl->be, t->src[0]->data, t->src[1]->data, (const int32_t *)t->src[2]->data, (const float *)t->src[3]->data, (float *)t->data,
			                     t->src[0]->type == GGML_TYPE_F16, ud == &conv_slots_own[1], t->ne[0], t->src[3]->ne[0], sts ? t->src[2]->ne[0] : t->ne[2],
			                     (int64_t)(t->src[0]->nb[sts ? 1 : 2] / ggml_type_size(t->src[0]->type)), sts ? (const int32_t *)sts->data : nullptr) != 0) return GGML_STATUS_FAILED;
			continue;
#else
			return GGML_STATUS_FAILED;
#endif
		}
		if (custom_params(t).userdata == &gdn_slots_own || custom_params(t).userdata == &gdn_slots_own_tiled) {
#ifdef SKEIN_GGML_CUDA_KERNELS
			const ggml_tensor *pool = t->src[5], *sts = t->src[7];   /* (compiler 4, item 1+4: a flat token batch's starts; its sequences the slots') */
			if (skein_gdn_slots(pl->be, (const float *)t->src[0]->data, (const float *)t->src[1]->data, (const float *)t->src[2]->data, (const float *)t->src[3]->data,
			                    (const float *)t->src[4]->data, pool->data, pool->type == GGML_TYPE_F16, (const int32_t *)t->src[6]->data, (float *)t->data, t->ne[0], t->ne[1], t->ne[2], sts ? t->src[6]->ne[0] : t->ne[3], t->src[0]->ne[1], custom_params(t).userdata == &gdn_slots_own_tiled,
			                    (int64_t)(t->src[2]->nb[2] / 4), (int64_t)(t->src[2]->nb[3] / 4), sts ? (const int32_t *)sts->data : nullptr) != 0)
				return GGML_STATUS_FAILED;
			(void)pool;
			continue;
#else
			return GGML_STATUS_FAILED;
#endif
		}
		if (custom_params(t).userdata == &philox_own) {   /* float(philox(seed, offset) >> shift): the scalars read when they are computed */
			ggml_backend_synchronize(pl->be);
			auto scalar = [](const ggml_tensor *s) {
				if (s->type == GGML_TYPE_I32) { int32_t v; ggml_backend_tensor_get(s, &v, 0, 4); return (int64_t)v; }
				float v; ggml_backend_tensor_get(s, &v, 0, 4); return (int64_t)v;
			};
			int64_t n = ggml_nelements(t), shift = scalar(t->src[2]);
			std::vector<uint32_t> bits(n);
			philox_words((uint64_t)scalar(x), (uint64_t)scalar(w), bits.data(), n);
			std::vector<float> f(n);
			for (int64_t e = 0; e < n; e++) f[e] = (float)(shift >= 32 ? 0u : bits[e] >> shift);
			ggml_backend_tensor_set(t, f.data(), 0, n * sizeof(float));
			continue;
		}
		if (custom_params(t).userdata == &scatter_max_own || custom_params(t).userdata == &scatter_min_own) {
			bool mx = custom_params(t).userdata == &scatter_max_own;
			ggml_backend_synchronize(pl->be);
			const ggml_tensor *u = t->src[1], *ix = t->src[2];
			int64_t R = x->ne[0], M = x->ne[1], N = ix->ne[0];
			auto combine = [&](auto zero) -> bool {   /* (float or int32_t, as the tensors hold them) */
				using E = decltype(zero);
				std::vector<E> mv(R * M), uv(R * N);
				std::vector<int32_t> iv(N);
				std::vector<uint8_t> seen(M, 0);
				ggml_backend_tensor_get(x, mv.data(), 0, mv.size() * sizeof(E));
				ggml_backend_tensor_get(u, uv.data(), 0, uv.size() * sizeof(E));
				ggml_backend_tensor_get(ix, iv.data(), 0, iv.size() * sizeof(int32_t));
				for (int64_t i = 0; i < N; i++) {
					if (iv[i] < 0 || iv[i] >= M) return false;   /* (out of range: the plan's index checks say so before) */
					E *d = &mv[(size_t)iv[i] * R];
					const E *src = &uv[(size_t)i * R];
					bool first = !seen[iv[i]];
					seen[iv[i]] = 1;
					for (int64_t e = 0; e < R; e++)
						if (first || src[e] != src[e] || (d[e] == d[e] && (mx ? src[e] > d[e] : src[e] < d[e]))) d[e] = src[e];   /* (NaN wins) */
				}
				ggml_backend_tensor_set(t, mv.data(), 0, mv.size() * sizeof(E));
				return true;
			};
			if (!(t->type == GGML_TYPE_I32 ? combine((int32_t)0) : combine(0.0f))) return GGML_STATUS_FAILED;
			continue;
		}
		if (custom_params(t).userdata == &scatter_add_own) {
			ggml_backend_synchronize(pl->be);
			const ggml_tensor *u = t->src[1], *ix = t->src[2];
			int64_t R = x->ne[0], M = x->ne[1], N = ix->ne[0];
			std::vector<float> mv(R * M), uv(R * N), acc(R * M, 0.0f);
			std::vector<int32_t> iv(N);
			ggml_backend_tensor_get(x, mv.data(), 0, mv.size() * sizeof(float));
			ggml_backend_tensor_get(u, uv.data(), 0, uv.size() * sizeof(float));
			ggml_backend_tensor_get(ix, iv.data(), 0, iv.size() * sizeof(int32_t));
			for (int64_t i = 0; i < N; i++) {
				if (iv[i] < 0 || iv[i] >= M) return GGML_STATUS_FAILED;   /* (out of range: the plan's index checks say so before) */
				float *d = &acc[(size_t)iv[i] * R];
				const float *src = &uv[(size_t)i * R];
				for (int64_t e = 0; e < R; e++) d[e] += src[e];
			}
			for (size_t e = 0; e < mv.size(); e++) mv[e] += acc[e];
			ggml_backend_tensor_set(t, mv.data(), 0, mv.size() * sizeof(float));
			continue;
		}
#ifdef SKEIN_GGML_CUDA_KERNELS
		const bool det = custom_params(t).userdata != nullptr;
		if (skein_q4k_mma_mul(pl->be, w->data, (const float *)x->data, (float *)t->data, x->ne[0], t->ne[0], t->ne[1], det) != 0) return GGML_STATUS_FAILED;
#else
		(void)x; (void)w;
		return GGML_STATUS_FAILED;
#endif
	}
#ifdef SKEIN_GGML_VULKAN_KERNELS
	if (devs[pl->dev].vulkan && !vkb.flush()) return GGML_STATUS_FAILED;
#endif
	if (!capturing) ggml_backend_synchronize(pl->be);
	return GGML_STATUS_SUCCESS;
}

sk_status oom(const Plan *pl, const char *what, uint64_t more = 0);
/* (round 96) the value of a Tr::host_scalar() step at this run */
int64_t read_i64(const DLManagedTensorVersioned *t);
bool scalar_value(const sk_program *p, Plan *pl, int32_t k, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, int64_t &v, int depth = 0)
{
	const sk_step &x = p->steps[k];
	if (depth > 8) return false;
	if (x.has_range == 1 && x.lo == x.hi) { v = x.lo; return true; }
	if (x.kind == SK_STEP_INPUT) { for (InSpec &is : pl->ins) if (is.step == k) { v = read_i64(inputs[is.index]); return true; } return false; }
	if (x.kind != SK_STEP_OP) return false;
	int64_t a, b;
	switch (x.op) {
	case SKOP_CONSTANT: if (!scalars) return false; v = scalars[x.index].i; return true;
	case SKOP_RESHAPE: case SKOP_CONTIGUOUS: case SKOP_BROADCAST_TO: case SKOP_CAST: return scalar_value(p, pl, x.operands[0], inputs, scalars, v, depth + 1);
	case SKOP_ADD: case SKOP_SUB: case SKOP_MUL:
		if (!scalar_value(p, pl, x.operands[0], inputs, scalars, a, depth + 1) || !scalar_value(p, pl, x.operands[1], inputs, scalars, b, depth + 1)) return false;
		v = x.op == SKOP_ADD ? a + b : x.op == SKOP_SUB ? a - b : a * b;
		return true;
	default: return false;
	}
}

/* may_defer (round 96): a run whose results all stay on this device (no destination in host memory, no guard's flag to read back, no operation
 * on the host) returns once its work is queued; the tensors it reads and writes hold its event (GT::ev) */
uint64_t temp_mark(const Plan *pl);
void temp_grew(Plan *pl, uint64_t before);
/* the flags of a plan's deferred runs read (see GuardBox): a run that defers reads those whose event has happened, one that waits all */
sk_status guards_check(Plan *pl, bool all)
{
	if (!pl->box) return SK_OK;
	box_check(*pl->box, all);
	return box_raise(pl->box, cur_owner());
}
sk_status run_plan_raw(Plan *pl, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs, bool may_defer)
{
	if (pl->delay_us < 0) return fail(SK_E_BACKEND, "ggml: every run on %s fails (the test hook pass_delay_us=-1)", devs[pl->dev].name.c_str());
	for (auto &h : pl->held) if (h->where && !wbuf_restore(h.get())) return oom(pl, "its weights (brought back to the device)");   /* (moved away: sk_graph_reside) */
#ifdef SKEIN_GGML_CUDA_KERNELS
	if (pl->pool_test) { size_t fr = 0, tot = 0; ggml_backend_dev_memory(devs[pl->dev].dev, &fr, &tot); skein_pool_alloc_test(pl->be, fr + (256u << 20)); }
#endif
	auto tr0 = std::chrono::steady_clock::now();
	timespec cpu0; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu0);
	std::lock_guard<std::mutex> g(pl->run_mu);
	if (pl->box) if (sk_status ge = guards_check(pl, !may_defer)) return ge;   /* (the runs deferred before: a run that waits reads all, one that defers all but the newest) */
	const sk_program *p = pl->p;
	std::vector<DLManagedTensorVersioned *> made(p->noutputs, nullptr);
	std::vector<std::pair<ggml_tensor *, std::pair<void *, ggml_backend_buffer_t>>> restore;
	/* (the leaves bound to this run's memory unbound whichever way it returns: round 56, a run refused after a host input was bound where it is
	 * left the leaf on the caller's memory, and the next run wrote its input into it, freed by then) */
	restore.reserve(pl->ins.size() + pl->outs.size());   /* (a Trainer's step binds 900: not grown by doubling) */
	struct RestoreLeaves { decltype(restore) &r; ~RestoreLeaves() { for (auto &e : r) { e.first->data = e.second.first; e.first->buffer = e.second.second; } } } restore_leaves{ restore };
	for (auto &e : pl->small_scalars)   /* (exact_ints(): its arithmetic in Float32 took the scalar within this bound) */
		if (scalars && (scalars[e.first].i < -e.second || scalars[e.first].i > e.second))
			return fail_elsewhere( "ggml: a scalar of the graph is %lld, past 2^%d: its arithmetic runs in Float32 here, exact for such values only within 2^%d (run it on another device)",
			            (long long)scalars[e.first].i, 63 - __builtin_clzll((uint64_t)e.second), 63 - __builtin_clzll((uint64_t)e.second));
	std::unordered_set<ggml_tensor *> uploaded;
	struct Borrowed { std::vector<ggml_backend_buffer_t> b; ~Borrowed() { for (ggml_backend_buffer_t x : b) ggml_backend_buffer_free(x); } } borrowed;   /* (host inputs read where they are) */
	struct XferRun : Xfer { using Xfer::Xfer; ~XferRun() { if (pending) ggml_backend_synchronize(be); } } xf(pl->be);   /* (the run's copies; ended before what they read goes) */
	/* the binding of this run, looked up once (and its signature: see Plan::bind_sig; the input loop below changes a layout at most once, the run after it is another signature) */
	std::vector<GT *> in_gt(pl->ins.size()), out_gt(pl->outs.size());   /* (each input's and destination's device tensor, looked up once) */
	for (size_t q = 0; q < pl->ins.size(); q++) in_gt[q] = gt_of(inputs[pl->ins[q].index]);
	for (size_t k = 0; k < pl->outs.size(); k++) out_gt[k] = pl->outs[k].alias_input < 0 ? gt_of(outputs[k]) : nullptr;
	std::vector<uintptr_t> sig;   /* (the binding's signature: see Plan::bind_sig) */
	sig.reserve(pl->ins.size() * 6 + pl->outs.size() * 7);
	for (size_t q = 0; q < pl->ins.size(); q++) {
		const GT *g = in_gt[q];
		sig.insert(sig.end(), { (uintptr_t)g, g ? (uintptr_t)g->t->data : 0, g ? (uintptr_t)g->buf : 0, g ? (uintptr_t)g->layout : 0, g ? (uintptr_t)ggml_nbytes(g->t) : 0, g ? (uintptr_t)g->t->type : 0 });
	}
	for (size_t k = 0; k < pl->outs.size(); k++) {
		const GT *g = out_gt[k];
		sig.insert(sig.end(), { (uintptr_t)(g && outputs[k] != &g->m), (uintptr_t)g, g ? (uintptr_t)g->t->data : 0, g ? (uintptr_t)g->buf : 0, g ? (uintptr_t)g->layout : 0, g ? (uintptr_t)ggml_nbytes(g->t) : 0, g ? (uintptr_t)g->dev : 0 });
	}
	const bool bind_hit = pl->bind_valid && pl->bind_sig == sig;
	if (!bind_hit) { pl->bind_valid = false; pl->in_fast.assign(pl->ins.size(), 0); }   /* (what the analysis and the loop below make is valid when the run ends: a refused run leaves no half-made one) */
	/* inputs */
	for (size_t q = 0; q < pl->ins.size(); q++) {
		InSpec &is = pl->ins[q];
		ggml_tensor *leaf = is.leaf;
		if (bind_hit && pl->in_fast[q]) {   /* (a device tensor of this device used where it is, as the last run with this binding found: nothing else to look at) */
			restore.push_back({ leaf, { leaf->data, leaf->buffer } });
			leaf->data = in_gt[q]->t->data; leaf->buffer = in_gt[q]->buf;
			continue;
		}
		const DLManagedTensorVersioned *t = inputs[is.index];
		GT *gt = in_gt[q];
		const bool plain_now = gt && gt->layout == is.layout;
		if (is.raw) {   /* (VIS_WIDEN) a device tensor of ours, held widened: read there, copied as it is; else the bytes uploaded, widened (below) */
			is.wop->copy = gt && gt->dev == pl->dev && gt->t->type == is.wide->type && ggml_nbytes(gt->t) == ggml_nbytes(is.wide) && gt->layout == LAYOUT_PLAIN;
			if (is.wop->copy) {
				restore.push_back({ leaf, { leaf->data, leaf->buffer } });
				restore.push_back({ is.wide, { is.wide->data, is.wide->buffer } });
				leaf->data = is.wide->data = gt->t->data; leaf->buffer = is.wide->buffer = gt->buf;
				continue;
			}
		}
		if (gt && gt->layout != is.layout && gt->dev == pl->dev && gt->zero) gt->layout = is.layout;   /* (zeros: the same in either order) */
		else if (gt && gt->layout != is.layout && gt->dev == pl->dev) { gt_wait(gt); heads_transpose(gt->t, gt->dev); gt->layout = is.layout; }   /* (a state crossing into or out of ggml's order: once) */
		else if (gt && gt->dev != pl->dev && gt->layout != LAYOUT_PLAIN) { heads_transpose(gt->t, gt->dev); gt->layout = LAYOUT_PLAIN; }   /* (another device's: read as it means) */
		/* a cache updated in place: the output's memory, which holds the input's contents first */
		if (is.alias_target) {
			int k = -1;
			for (size_t o = 0; o < pl->outs.size(); o++) if (pl->outs[o].alias_input == (int)q) k = (int)o;
			if (k >= 0) {
				DLManagedTensorVersioned *dst = outputs[k];
				GT *dg = gt_of(dst);
				if (!dg || dg->dev != pl->dev) {   /* no destination of ours: a new device tensor */
					const sk_step &s = p->steps[pl->outs[k].step];
					GT *n = gt_new(pl->dev, s.dtype, s.ndim, s.dims);
					if (!n) return fail(SK_E_OUT_OF_MEMORY, "ggml: no memory for a cache");
					made[k] = &n->m;
					dg = n;
				}
				if (!same_memory(dg->t, gt ? gt->t : nullptr)) {   /* the input's contents into it */
					if (gt && gt->dev == pl->dev) { gt_wait(gt); gt_wait(dg); ggml_backend_tensor_copy(gt->t, dg->t); }
					else if (t->dl_tensor.device.device_type == kDLCPU && contiguous(t->dl_tensor)) {
						ggml_backend_tensor_set(dg->t, (const uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset, 0, ggml_nbytes(dg->t));
						if (is.layout == LAYOUT_HEADS_T) heads_transpose(dg->t, pl->dev);   /* (from the host: into ggml's order, as an input's) */
					}
					else return fail(SK_E_UNSUPPORTED, "ggml: a cache from another device (input %d, device %d, here %d)", (int)is.index, gt ? gt->dev : -1, pl->dev);
					dg->layout = is.layout;
				}
				restore.push_back({ leaf, { leaf->data, leaf->buffer } });
				leaf->data = dg->t->data; leaf->buffer = dg->buf;
				continue;
			}
		}
		if (gt && gt->dev == pl->dev && gt->t->type == leaf->type && ggml_nbytes(gt->t) == ggml_nbytes(leaf)) {   /* used where it is */
			if (is.bound && gt->t->type == GGML_TYPE_I32 && !(gt->ranged && gt->rlo >= -is.bound && gt->rhi <= is.bound)) {   /* (exact_ints(): read back to be checked, as a host input is: round 74;
				                                                                                                       * round 96: not when the run that wrote it proves it) */
				std::vector<int64_t> x = read_i64s(t);
				for (size_t q = 0; q < x.size(); q++)
					if (x[q] < -is.bound || x[q] > is.bound) {
						for (auto &r : restore) { r.first->data = r.second.first; r.first->buffer = r.second.second; }
						for (auto *m : made) if (m) m->deleter(m);
						int lg = 63 - __builtin_clzll((uint64_t)is.bound);
						return fail_elsewhere( "ggml: an input of %s holds %lld (element %zu), past 2^%d: its arithmetic runs in Float32 here, exact for such inputs only within 2^%d (run it on another device)",
						            sk_dtype_name((sk_dtype)is.dt), (long long)x[q], q, lg, lg);
					}
			}
			restore.push_back({ leaf, { leaf->data, leaf->buffer } });
			leaf->data = gt->t->data; leaf->buffer = gt->buf;
			if (!bind_hit && plain_now && !is.bound && !is.raw && !is.alias_target) pl->in_fast[q] = 1;
			continue;
		}
		if (ggml_nbytes(leaf) == 0) continue;   /* (no elements: nothing to upload, and ggml gives such a leaf no memory) */
		int64_t first = 0;
		if (GT *vg = gt ? nullptr : gt_view_of(t, &first)) {   /* (round 103) rows of a device tensor of this device, a pipeline piece's: read where they are */
			const int64_t n = numel(t->dl_tensor);
			if (vg->dev == pl->dev && vg->t->type == leaf->type && n == ggml_nelements(leaf) && ggml_is_contiguous(leaf)) {
				if (is.bound && leaf->type == GGML_TYPE_I32) {   /* (exact_ints(), as above) */
					std::vector<int32_t> x((size_t)n);
					ggml_backend_tensor_get(vg->t, x.data(), (size_t)first * 4, (size_t)n * 4);
					for (size_t q = 0; q < x.size(); q++)
						if (x[q] < -is.bound || x[q] > is.bound) {
							for (auto &r : restore) { r.first->data = r.second.first; r.first->buffer = r.second.second; }
							for (auto *m : made) if (m) m->deleter(m);
							return fail_elsewhere("ggml: an input of %s holds %lld (element %zu), past its exact range here (run it on another device)", sk_dtype_name((sk_dtype)is.dt), (long long)x[q], q);
						}
				}
				restore.push_back({ leaf, { leaf->data, leaf->buffer } });
				leaf->data = (uint8_t *)vg->t->data + (size_t)first * ggml_type_size(leaf->type); leaf->buffer = vg->buf;
				continue;
			}
		}
		if (t->dl_tensor.device.device_type != kDLCPU || !contiguous(t->dl_tensor)) return fail(SK_E_UNSUPPORTED, "ggml: an input in memory it cannot read (a contiguous host or ggml tensor)");
		uint8_t *at = (uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset;
		if (is.bound && (is.dt == SK_INT64 || is.dt == SK_UINT64 || is.dt == SK_INT32 || is.dt == SK_UINT32)) {   /* (exact_ints(): its arithmetic in Float32 took it within is.bound) */
			int64_t n = ggml_nelements(leaf);
			for (int64_t q = 0; q < n; q++) {
				int64_t x = is.dt == SK_INT32 ? ((const int32_t *)at)[q] : is.dt == SK_UINT32 ? (int64_t)((const uint32_t *)at)[q] : ((const int64_t *)at)[q];
				if ((x < -is.bound || x > is.bound) && x >= INT32_MIN && x <= INT32_MAX) {   /* (past Int32: the error below) */
					for (auto &r : restore) { r.first->data = r.second.first; r.first->buffer = r.second.second; }
					for (auto *m : made) if (m) m->deleter(m);
					int lg = 63 - __builtin_clzll((uint64_t)is.bound);
					return fail_elsewhere( "ggml: an input of %s holds %lld (element %lld), past 2^%d: its arithmetic runs in Float32 here, exact for such inputs only within 2^%d (run it on another device)",
					            sk_dtype_name((sk_dtype)is.dt), (long long)x, (long long)q, lg, lg);
				}
			}
		}
		if (leaf->data == lazy_mark && pl->host_mem && held(is.dt) == is.dt && is.layout == LAYOUT_PLAIN && (uintptr_t)at % ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(pl->be)) == 0) {
			/* in host memory: read where it is, this run (no copy of the caller's tensor next to it) */
			ggml_backend_buffer_t hb = ggml_backend_cpu_buffer_from_ptr(at, ggml_nbytes(leaf));
			borrowed.b.push_back(hb);
			restore.push_back({ leaf, { leaf->data, leaf->buffer } });
			leaf->data = at; leaf->buffer = hb;
			continue;
		}
		if (leaf->data == lazy_mark && !pl->host_mem && is.layout == LAYOUT_PLAIN && ggml_nbytes(leaf) <= 256) {   /* a small input: its place in the plan's shared buffer */
			const size_t al = std::max<size_t>(32, ggml_backend_get_alignment(pl->be));
			if (!pl->spool) {
				size_t cap = 0;
				for (const InSpec &o : pl->ins) if (o.leaf->data == lazy_mark && o.layout == LAYOUT_PLAIN && ggml_nbytes(o.leaf) > 0 && ggml_nbytes(o.leaf) <= 256) cap += (ggml_nbytes(o.leaf) + al - 1) / al * al;
				pl->spool = cap ? ggml_backend_alloc_buffer(pl->be, cap) : nullptr;
				if (pl->spool) { pl->spool_cap = cap; pl->shost.assign(cap, 0); pl->lbufs.push_back(pl->spool); }
			}
			const size_t nbq = (ggml_nbytes(leaf) + al - 1) / al * al;
			if (pl->spool && pl->spool_used + nbq <= pl->spool_cap) {
				leaf->data = nullptr;
				ggml_backend_tensor_alloc(pl->spool, leaf, (uint8_t *)ggml_backend_buffer_get_base(pl->spool) + pl->spool_used);
				pl->spooled[leaf] = pl->spool_used;
				pl->spool_used += nbq;
				uploaded.insert(leaf);
			}
		}
		if (leaf->data == lazy_mark) {   /* an input uploaded: memory of its own from now on (its views follow) */
			ggml_backend_buffer_t lb = ggml_backend_alloc_buffer(pl->be, ggml_nbytes(leaf));
			if (!lb) { for (auto &r : restore) { r.first->data = r.second.first; r.first->buffer = r.second.second; } for (auto *m : made) if (m) m->deleter(m); return fail(SK_E_OUT_OF_MEMORY, "ggml: no memory for an input"); }
			pl->lbufs.push_back(lb);
			leaf->data = nullptr;
			ggml_backend_tensor_alloc(lb, leaf, ggml_backend_buffer_get_base(lb));
			uploaded.insert(leaf);
		}
		const uint8_t *src = (const uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset;
		if ((is.dt == SK_INT64 || is.dt == SK_UINT64 || is.dt == SK_UINT32) && held(is.dt) == SK_INT32) {   /* (held as Int32: a value that does not fit is an error, not wrapped) */
			int64_t n = ggml_nelements(leaf);
			for (int64_t q = 0; q < n; q++) {
				int64_t x = is.dt == SK_UINT32 ? (int64_t)((const uint32_t *)src)[q] : ((const int64_t *)src)[q];
				bool bad = is.dt == SK_UINT64 ? ((const uint64_t *)src)[q] > (uint64_t)INT32_MAX : (x < INT32_MIN || x > INT32_MAX);
				if (bad) {
					for (auto &r : restore) { r.first->data = r.second.first; r.first->buffer = r.second.second; }
					for (auto *m : made) if (m) m->deleter(m);
					return fail(SK_E_VALUE, "ggml: an input of %s holds %lld (element %lld), which does not fit the Int32 ggml holds it as", sk_dtype_name((sk_dtype)is.dt), (long long)x, (long long)q);
				}
			}
		}
		if (auto po = pl->spooled.find(leaf); po != pl->spooled.end() && leaf->buffer == pl->spool) {   /* (made on the host, uploaded with the others below) */
			uint8_t *dst = pl->shost.data() + po->second;
			if (held(is.dt) != is.dt && !is.raw) to_held(is.dt, src, dst, ggml_nelements(leaf), last_dim(t->dl_tensor)); else memcpy(dst, src, ggml_nbytes(leaf));
			pl->spool_dirty = std::max(pl->spool_dirty, po->second + ggml_nbytes(leaf));
		}
		else 		if (held(is.dt) != is.dt && !is.raw) xf.set_held(leaf, is.dt, src, last_dim(t->dl_tensor));   /* (Int64 positions and token ids as Int32, ...) */
		else if (is.layout != LAYOUT_HEADS_T) xf.set(leaf, src, 0, ggml_nbytes(leaf));
		else {
			xf.finish();
			ggml_backend_tensor_set(leaf, src, 0, ggml_nbytes(leaf));
			heads_transpose(leaf, pl->dev);   /* from the host: into ggml's order */
		}
		if (is.raw) { restore.push_back({ is.wide, { is.wide->data, is.wide->buffer } }); is.wide->data = leaf->data; is.wide->buffer = leaf->buffer; }   /* (not read: the bytes are widened) */
	}
	if (pl->spool_dirty) {   /* the small inputs made above: one copy */
		ggml_tensor pt;
		memset(&pt, 0, sizeof pt);
		pt.type = GGML_TYPE_I8;
		pt.ne[0] = (int64_t)pl->spool_dirty; pt.ne[1] = pt.ne[2] = pt.ne[3] = 1;
		pt.nb[0] = 1; pt.nb[1] = pt.nb[2] = pt.nb[3] = pl->spool_dirty;
		pt.buffer = pl->spool; pt.data = ggml_backend_buffer_get_base(pl->spool);
		xf.set(&pt, pl->shost.data(), 0, pl->spool_dirty);
		pl->spool_dirty = 0;
	}
	pl->last_sets = xf.nsets;
	if (!uploaded.empty())   /* (the views of the inputs that got memory of their own) */
		for (int k = 0; k < ggml_graph_n_nodes(pl->gf); k++) {
			ggml_tensor *n = ggml_graph_node(pl->gf, k);
			if (n->view_src && uploaded.count(n->view_src)) { n->data = (char *)n->view_src->data + n->view_offs; n->buffer = n->view_src->buffer; }
		}
	if (pl->scalar_held.size() != pl->scalars.size()) pl->scalar_held.assign(pl->scalars.size(), { -2, 0 });
	for (size_t k = 0; k < pl->scalars.size(); k++) {
		std::pair<int, uint32_t> &h = pl->scalar_held[k];
		bool fresh = h.first == -2;
		if (fresh) {
			int32_t step = -1;
			for (uint32_t i = 0; i < p->nsteps && step < 0; i++) if (p->steps[i].kind == SK_STEP_OP && p->steps[i].op == SKOP_CONSTANT && p->steps[i].index == pl->scalars[k].first) step = (int32_t)i;
			h.first = step >= 0 ? p->steps[step].dtype : -1;
		}
		scalar_into(pl->scalars[k].second, scalars[pl->scalars[k].first], h.first, h, fresh);
	}
	/* positions and masks of attention_kv */
	std::map<int32_t, int64_t> posv;   /* each position read once (from the device it may be on) */
	std::map<int32_t, std::vector<int64_t>> rowv;   /* attention_kv with slots: the positions and the slots of the rows, read once */
	auto row_values = [&](int32_t step) -> const std::vector<int64_t> & {
		auto it = rowv.find(step);
		if (it != rowv.end()) return it->second;
		std::vector<int64_t> &r = rowv[step];
		const sk_step &s = p->steps[step];
		std::vector<int32_t> parts;
		if (s.kind == SK_STEP_OP && s.op == SKOP_CONCAT) parts.assign(s.operands, s.operands + s.noperands); else parts.push_back(step);
		for (int32_t k : parts) for (InSpec &is : pl->ins) if (is.step == k) { std::vector<int64_t> x = read_i64s(inputs[is.index]); r.insert(r.end(), x.begin(), x.end()); }
		return r;
	};
	for (LenView &lv : pl->len_views) {   /* (round 91) flash attention over the positions in use, rounded up to 256 (the checks of the positions: below) */
		int64_t end = 0;
		if (lv.prompts > 0) {
			const std::vector<int64_t> &sts = row_values(lv.starts_step);
			int64_t k = 0;
			for (size_t r = 0; r + 1 < sts.size(); r++) k += sts[r + 1] - sts[r] >= 2;
			lv.t->ne[lv.axis] = k >= lv.prompts ? lv.MAX : 0;
			continue;
		}
		if (lv.starts_step >= 0) {   /* (a flat token batch's first sequence of two or more tokens: to its end) */
			const std::vector<int64_t> &ps = row_values(lv.pos_step), &sts = row_values(lv.starts_step);
			for (size_t r = 0; r + 1 < sts.size() && r < ps.size(); r++) if (sts[r + 1] - sts[r] >= 2) { end = ps[r] + sts[r + 1] - sts[r]; break; }
		} else if (lv.rows) { for (int64_t q : row_values(lv.pos_step)) end = std::max(end, q + lv.T); }
		else {
			if (!posv.count(lv.pos_step)) for (InSpec &is : pl->ins) if (is.step == lv.pos_step) posv[lv.pos_step] = read_i64(inputs[is.index]);
			end = posv[lv.pos_step] + lv.T;
		}
		lv.t->ne[lv.axis] = std::min(lv.MAX, std::max<int64_t>(256, (end + 255) / 256 * 256));
	}
	for (Aux &a : pl->aux) {
		if (a.kind >= AUX_VL_ROWS && a.kind <= AUX_VL_FOUT) {   /* (compiler 4, item 1+4) the flat token batch: from each sequence's position, slot and start */
			if (a.kind == AUX_VL_ZERO) {   /* (the output's rows before the attention's are written: every token's is, the row past them takes what is not used) */
				if (!a.filled) { xf.set_vec(a.t, std::vector<float>((size_t)a.t->ne[0] * (size_t)a.t->ne[1], 0.0f)); a.filled = true; }
				continue;
			}
			const std::vector<int64_t> &ps = row_values(a.pos_step), &ss = row_values(a.slot_step), &sts = row_values(a.starts_step);
			const int64_t R = a.R, N = a.N, VB = a.T;
			auto bad = [&](const char *why, long long x) -> sk_status {
				for (auto &r : restore) { r.first->data = r.second.first; r.first->buffer = r.second.second; }
				for (auto *m : made) if (m) m->deleter(m);
				return fail(SK_E_VALUE, "attention_kv() of a flat token batch: %s (%lld)", why, x);
			};
			if ((int64_t)ps.size() < R || (int64_t)ss.size() < R || (int64_t)sts.size() < R + 1) return bad("fewer positions, slots or starts than sequences", (long long)R);
			if (sts[0] != 0 || sts[R] != N) return bad("the starts must begin at 0 and end at the tokens' number", (long long)sts[R]);
			for (int64_t r = 0; r < R; r++) {
				if (sts[r + 1] < sts[r]) return bad("the starts go back at sequence", (long long)r);
				if (ss[r] < 0 || ss[r] >= a.S) return bad("a slot outside the pools at sequence", (long long)r);
				if (ps[r] < 0 || ps[r] + sts[r + 1] - sts[r] > a.MAX) return bad("a sequence's tokens do not fit its cache at sequence", (long long)r);
			}
			if (a.kind == AUX_VL_ROWS) {
				std::vector<int64_t> v((size_t)(N * a.hk));
				for (int64_t r = 0; r < R; r++) for (int64_t i = sts[r]; i < sts[r + 1]; i++) for (int64_t h = 0; h < a.hk; h++) {
					const int64_t pos = ps[r] + i - sts[r];
					v[(size_t)(i * a.hk + h)] = a.bypos ? ss[r] * a.MAX + pos : (ss[r] * a.hk + h) * a.MAX + pos;
				}
				xf.set_vec(a.t, v);
				continue;
			}
			/* the rows (the sequences of one token, in order) and the blocks (the others', VB consecutive queries; a block that would pass the end of the
			 * cache starts earlier, its queries before the sequence's tokens unused) */
			const int64_t D = a.D;
			std::vector<int32_t> didx((size_t)D, 0), dsl((size_t)D, (int32_t)ss[0]), dsp((size_t)(2 * D), 0), pidx((size_t)(a.NB * VB), 0), psl((size_t)a.NB, (int32_t)ss[0]), psp((size_t)(2 * a.NB), 0);
			std::vector<int64_t> dout((size_t)D, N), pout((size_t)(a.NB * VB), N), dpos((size_t)D, 0), ppos((size_t)a.NB, 0);
			for (int64_t r = 0; r < D; r++) dsp[(size_t)(2 * r)] = (int32_t)ss[0];
			for (int64_t b = 0; b < a.NB; b++) psp[(size_t)(2 * b)] = (int32_t)ss[0];
			int64_t nd = 0, nb = 0, fr = -1;   /* fr: the sequence flash attention takes (fa_first: the first of two or more tokens) */
			if (a.fa_first) for (int64_t r = 0; r < R && fr < 0; r++) if (sts[r + 1] - sts[r] >= 2) fr = r;
			if (a.kind == AUX_VL_FOUT || a.kind == AUX_VL_FMASK) {
				const int64_t f0 = fr < 0 ? 0 : sts[fr], f1 = fr < 0 ? 0 : sts[fr + 1];
				if (a.kind == AUX_VL_FOUT) {
					std::vector<int64_t> fo((size_t)N, N);
					for (int64_t i = f0; i < f1; i++) fo[(size_t)i] = i;
					xf.set_vec(a.t, fo);
				} else {   /* its tokens see their sequence's keys up to their positions (within the window); the others key 0 alone (a result dropped) */
					const int64_t rows_n = a.t->ne[1];
					std::vector<ggml_fp16_t> m((size_t)(a.MAX * rows_n), ggml_fp32_to_fp16(-INFINITY));
					const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
					for (int64_t i = 0; i < N; i++) {
						if (i < f0 || i >= f1) { m[(size_t)(i * a.MAX)] = zero; continue; }
						const int64_t q = ps[fr] + i - f0;
						for (int64_t c = a.window ? std::max<int64_t>(0, q - a.window + 1) : 0; c <= q; c++) m[(size_t)(i * a.MAX + c)] = zero;
					}
					xf.set_vec(a.t, m);
				}
				continue;
			}
			for (int64_t r = 0; r < R; r++) {
				const int64_t len = sts[r + 1] - sts[r];
				if (r == fr) continue;   /* (flash attention's) */
				if (len == 1) {
					if (nd >= D) return bad("more sequences of one token than the plan has rows", (long long)nd);
					didx[(size_t)nd] = (int32_t)sts[r]; dsl[(size_t)nd] = (int32_t)ss[r]; dsp[(size_t)(2 * nd)] = (int32_t)ss[r]; dsp[(size_t)(2 * nd + 1)] = (int32_t)ps[r]; dpos[(size_t)nd] = ps[r]; dout[(size_t)nd] = sts[r];
					nd++;
				} else for (int64_t k = 0; k < len; k += VB) {
					if (nb >= a.NB) return bad("more blocks than the plan has", (long long)nb);
					int64_t bpos = ps[r] + k, btok = sts[r] + k;
					if (bpos + VB > a.MAX) { const int64_t sh = bpos + VB - a.MAX; bpos -= sh; btok -= sh; }
					psl[(size_t)nb] = (int32_t)ss[r]; psp[(size_t)(2 * nb)] = (int32_t)ss[r]; psp[(size_t)(2 * nb + 1)] = (int32_t)bpos; ppos[(size_t)nb] = bpos;
					for (int64_t t = 0; t < VB; t++) {
						const int64_t tok = btok + t;
						const bool real = tok >= sts[r] && tok < sts[r + 1];
						pidx[(size_t)(nb * VB + t)] = real ? (int32_t)tok : 0;
						pout[(size_t)(nb * VB + t)] = real ? tok : N;
					}
					nb++;
				}
			}
			switch (a.kind) {
			case AUX_VL_DIDX: xf.set_vec(a.t, didx); break;
			case AUX_VL_DSLOT: xf.set_vec(a.t, dsl); break;
			case AUX_VL_DSP: xf.set_vec(a.t, dsp); break;
			case AUX_VL_DOUT: xf.set_vec(a.t, dout); break;
			case AUX_VL_PIDX: xf.set_vec(a.t, pidx); break;
			case AUX_VL_PSLOT: xf.set_vec(a.t, psl); break;
			case AUX_VL_PSP: xf.set_vec(a.t, psp); break;
			case AUX_VL_POUT: xf.set_vec(a.t, pout); break;
			default: {   /* the masks: row t of row (block) b sees the keys up to its position (and within the window) */
				const bool pm = a.kind == AUX_VL_PMASK;
				const int64_t B = pm ? a.NB : D, T = pm ? VB : 1, rows_n = a.t->ne[1];
				std::vector<ggml_fp16_t> m((size_t)(a.MAX * rows_n), ggml_fp32_to_fp16(-INFINITY));
				const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
				for (int64_t b = 0; b < B; b++) for (int64_t t = 0; t < T; t++) {
					const int64_t q = (pm ? ppos[(size_t)b] : dpos[(size_t)b]) + t;
					for (int64_t c = 0; c < a.MAX; c++) if (c <= q && (!a.window || q - c < a.window)) m[(size_t)((b * T + t) * a.MAX + c)] = zero;
				}
				xf.set_vec(a.t, m);
			}
			}
			continue;
		}
		if (a.kind == AUX_CAUSAL) {   /* (the same every run: once) */
			if (a.filled) continue;
			std::vector<ggml_fp16_t> m((size_t)(a.MAX * a.T));
			ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
			for (int64_t r = 0; r < a.T; r++) for (int64_t c = 0; c < a.MAX; c++) m[(size_t)(r * a.MAX + c)] = c <= r + a.MAX - a.T ? zero : ninf;
			xf.set_vec(a.t, m);
			a.filled = true;
			continue;
		}
		if (a.kind == AUX_SLOT_ROWS || a.kind == AUX_SLOT_MASK || a.kind == AUX_SLOT_IDX || a.kind == AUX_SLOT_POS) {
			const std::vector<int64_t> &ps = row_values(a.pos_step), &ss = row_values(a.slot_step);
			if ((int64_t)ps.size() < a.B || (int64_t)ss.size() < a.B) return fail(SK_E_VALUE, "ggml: attention_kv: %lld rows, %zu positions, %zu slots", (long long)a.B, ps.size(), ss.size());
			for (int64_t b = 0; b < a.B; b++) if (ps[b] < 0 || ps[b] > a.MAX - a.T || ss[b] < 0) {   /* (set_rows would write outside the slot, or the pool) */
				for (auto &r : restore) { r.first->data = r.second.first; r.first->buffer = r.second.second; }
				for (auto *m : made) if (m) m->deleter(m);
				return fail(SK_E_VALUE, "attention_kv(): row %lld at position %lld of slot %lld: its %lld new keys do not fit a cache of %lld positions", (long long)b, (long long)ps[b], (long long)ss[b], (long long)a.T, (long long)a.MAX);
			}
			if (a.kind == AUX_SLOT_ROWS) {
				std::vector<int64_t> r((size_t)(a.B * a.T * a.hk));
				for (int64_t b = 0; b < a.B; b++) for (int64_t t = 0; t < a.T; t++) for (int64_t h = 0; h < a.hk; h++)
					r[(size_t)((b * a.T + t) * a.hk + h)] = a.bypos ? ss[b] * a.MAX + ps[b] + t : (ss[b] * a.hk + h) * a.MAX + ps[b] + t;
				xf.set_vec(a.t, r);
			} else if (a.kind == AUX_SLOT_POS) {
				std::vector<int32_t> r((size_t)(2 * a.B));
				for (int64_t b = 0; b < a.B; b++) { r[(size_t)(2 * b)] = (int32_t)ss[b]; r[(size_t)(2 * b + 1)] = (int32_t)ps[b]; }
				xf.set_vec(a.t, r);
			} else if (a.kind == AUX_SLOT_IDX) {
				std::vector<int32_t> r((size_t)a.B);
				for (int64_t b = 0; b < a.B; b++) r[(size_t)b] = (int32_t)ss[b];
				xf.set_vec(a.t, r);
			} else {   /* (row -1: every row's, one after another) */
				const int64_t b0 = a.row < 0 ? 0 : a.row, b1 = a.row < 0 ? a.B : a.row + 1;
				std::vector<ggml_fp16_t> m((size_t)(a.MAX * a.T * (b1 - b0)));
				ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
				for (int64_t b = b0; b < b1; b++)
					for (int64_t r = 0; r < a.T; r++) for (int64_t c = 0; c < a.MAX; c++)
						m[(size_t)(((b - b0) * a.T + r) * a.MAX + c)] = c <= ps[b] + r && (!a.window || ps[b] + r - c < a.window) ? zero : ninf;
				xf.set_vec(a.t, m);
			}
			continue;
		}
		if (!posv.count(a.pos_step)) for (InSpec &is : pl->ins) if (is.step == a.pos_step) posv[a.pos_step] = read_i64(inputs[is.index]);
		int64_t pos = posv[a.pos_step];
		if (a.kind == AUX_ROWS && (pos < 0 || pos > a.MAX - a.T)) {   /* (set_rows would write outside the cache) */
			for (auto &r : restore) { r.first->data = r.second.first; r.first->buffer = r.second.second; }
			for (auto *m : made) if (m) m->deleter(m);
			return fail(SK_E_VALUE, "attention_kv(): at position %lld its %lld new keys do not fit a cache of %lld positions", (long long)pos, (long long)a.T, (long long)a.MAX);
		}
		if (a.kind == AUX_ROWS) {
			std::vector<int64_t> r((size_t)a.T);
			for (int64_t k = 0; k < a.T; k++) r[k] = pos + k;
			xf.set_vec(a.t, r);
		} else if (a.kind == AUX_POS32) {
			std::vector<int32_t> r((size_t)a.T);
			for (int64_t k = 0; k < a.T; k++) r[k] = (int32_t)(pos + k);
			xf.set_vec(a.t, r);
		} else {
			std::vector<ggml_fp16_t> m((size_t)(a.MAX * a.pad));
			ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
			for (int64_t r = 0; r < a.pad; r++) for (int64_t c = 0; c < a.MAX; c++) m[(size_t)(r * a.MAX + c)] = r < a.T && c <= pos + r && (!a.window || pos + r - c < a.window) ? zero : ninf;
			xf.set_vec(a.t, m);
		}
	}
	/* (round 83) states updated in place: a result whose destination is exactly the memory of an input of the run (computeInto() with a state as
	 * its own destination). The pairs of this run's binding; when they change (once, for a Generator), the result's node is put after every read of
	 * that input (writes_after_reads()) and the graph's memory laid out again. Only the pairs the binding makes: a pair of every result and input
	 * of the same size (another layer's state) reordered the whole graph and lost ggml-cuda's fusions */
	view_flags(pl);
	bool pairs_changed = false;
	for (const Plan::StatePair &sp : pl->state_pairs) if (sp.copy && sp.out->op == GGML_OP_NONE) sp.out->op = GGML_OP_CONT;   /* (the last run's copies made nothing: copies again until bound) */
	if (!bind_hit) {
	pl->bind_analyses++;
	pl->bind_valid = false;
	{
		std::vector<Plan::StatePair> want;
		/* (perf2) the inputs by the address of their device tensor: a result's input in its memory looked up, not searched for among all (a
		 * Trainer's step, 461 inputs and as many results: 0.7 ms of every step) */
		std::vector<std::pair<const void *, uint32_t>> in_at;   /* (flat and sorted: a node a map's entry is an allocation a run, 461 of them) */
		for (size_t q = 0; q < pl->ins.size(); q++) if (in_gt[q] && !pl->ins[q].alias_target && pl->ins[q].leaf) in_at.push_back({ in_gt[q]->t->data, (uint32_t)q });
		std::sort(in_at.begin(), in_at.end());
		for (size_t k = 0; k < pl->outs.size(); k++) {
			OutSpec &o = pl->outs[k];
			GT *dg = out_gt[k];
			ggml_tensor *b = copy_root(o.t);
			if (!dg || dg->dev != pl->dev || ggml_nbytes(dg->t) != ggml_nbytes(o.t) || (o.t->view_src && !b) || o.t->op == GGML_OP_NONE || !ggml_is_contiguous(o.t)) continue;
			auto at = std::equal_range(in_at.begin(), in_at.end(), std::make_pair((const void *)dg->t->data, (uint32_t)0), [](const auto &a, const auto &b) { return a.first < b.first; });
			if (at.first == at.second) continue;
			for (auto qe = at.first; qe != at.second; ++qe) {
				const uint32_t q = qe->second;
				const InSpec &is = pl->ins[q];
				GT *ig = in_gt[q];
				if (!ig || ig->buf != dg->buf || ig->t->data != dg->t->data || ggml_nbytes(ig->t) != ggml_nbytes(dg->t) || is.leaf->type != o.t->type || ig->layout != o.layout) continue;
				if (pl->in_viewed[q]) continue;
				if (b && copy_of(b, is.leaf) && !getenv("SKEIN_GGML_NO_COPY_IN_PLACE")) want.push_back({ b, is.leaf, false, true });
				else if (!o.t->view_src) want.push_back({ o.t, is.leaf, false });
			}
		}
		bool same_pairs = want.size() == pl->state_pairs.size();
		for (size_t q = 0; q < want.size() && same_pairs; q++) same_pairs = want[q].out == pl->state_pairs[q].out && want[q].in == pl->state_pairs[q].in;
		if (!same_pairs) {
			pairs_changed = true;
			set_state_pairs(pl, want);
		}
	}
	/* results into their destinations in our memory: the node computes there (no copy after the run) */
	pl->bind_memory.clear();
	auto unconvert = [&](OutSpec &o) {   /* (a state made ggml's copy into the input's memory but not computed there this run: a result in the graph's memory again, for good) */
		if (!o.into || o.t->src[1] != o.into) return;
		o.t->op = GGML_OP_CONT; o.t->src[1] = nullptr; o.t->flags = o.into_flags; o.no_into = true; pl->allocated = false;
	};
	/* (perf2) what the loop below asks of every result, found once a run instead of searched for among all inputs, results and pairs (a
	 * Trainer's step: 461 inputs and as many results, 1.2 ms of every step): the pairs by their result, the destinations given more than once,
	 * the inputs in device memory by their buffer, in order of address (with the furthest end so far: the inputs that overlap a range) */
	std::vector<std::pair<const ggml_tensor *, const Plan::StatePair *>> copy_pair;   /* (flat and sorted by the result, the last of equal ones first looked up) */
	std::vector<std::pair<const ggml_tensor *, const ggml_tensor *>> ok_pairs;
	for (const Plan::StatePair &sp : pl->state_pairs) {
		if (!sp.ok) continue;
		if (sp.copy) copy_pair.push_back({ sp.out, &sp });
		ok_pairs.push_back({ sp.out, sp.in });
	}
	std::stable_sort(copy_pair.begin(), copy_pair.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
	std::sort(ok_pairs.begin(), ok_pairs.end());
	std::vector<const DLManagedTensorVersioned *> given(outputs, outputs + pl->outs.size());
	std::sort(given.begin(), given.end());
	struct InRange { ggml_backend_buffer_t buf; const uint8_t *i0, *i1, *far; uint32_t q; };
	std::vector<InRange> in_buf;   /* (every input in device memory, by buffer, in order of address, with the furthest end so far within its buffer) */
	in_buf.reserve(pl->ins.size());
	for (size_t q = 0; q < pl->ins.size(); q++) if (GT *ig = in_gt[q]) { const uint8_t *i0 = (const uint8_t *)ig->t->data; in_buf.push_back({ ig->buf, i0, i0 + ggml_nbytes(ig->t), nullptr, (uint32_t)q }); }
	std::sort(in_buf.begin(), in_buf.end(), [](const InRange &a, const InRange &b) { return a.buf != b.buf ? a.buf < b.buf : a.i0 != b.i0 ? a.i0 < b.i0 : a.q < b.q; });
	{
		const uint8_t *far = nullptr;
		for (size_t r = 0; r < in_buf.size(); r++) {
			if (r == 0 || in_buf[r].buf != in_buf[r - 1].buf) far = nullptr;
			far = std::max(far, in_buf[r].i1);
			in_buf[r].far = far;
		}
	}
	for (size_t k = 0; k < pl->outs.size(); k++) {
		OutSpec &o = pl->outs[k];
		GT *dg = out_gt[k];
		const Plan::StatePair *cp = nullptr;   /* (widen round 11) its memory a copy of an input computed as nothing in the input's memory */
		if (ggml_tensor *b = copy_root(o.t)) if (auto it = std::upper_bound(copy_pair.begin(), copy_pair.end(), b, [](const ggml_tensor *v, const auto &e) { return v < e.first; }); it != copy_pair.begin() && std::prev(it)->first == b) cp = std::prev(it)->second;
		if (!dg || dg->dev != pl->dev || ggml_nbytes(dg->t) != ggml_nbytes(o.t) || (o.t->view_src && !cp) || o.t->op == GGML_OP_NONE || !ggml_is_contiguous(o.t)) { unconvert(o); continue; }
		bool twice = pl->out_twice[k] || std::count(std::lower_bound(given.begin(), given.end(), outputs[k]), std::upper_bound(given.begin(), given.end(), outputs[k]), outputs[k]) > 1;   /* a node that is two results, or a destination given twice: copied as before */
		/* a destination that is an input's memory too (computeInto() with a state as its own destination): copied after the run, as the
		 * node computing there would overwrite the input while other nodes still read it (round 46: a Qwen3.5 prefill of 3 tokens wrote a
		 * convolution state, the last 3 rows of [old; x], before the convolution read the old one; which came first was the order ggml's
		 * allocator found smallest, another on Apple's Metal than on the CUDA, Vulkan and x86 CPU devices) */
		const uint8_t *d0 = (const uint8_t *)dg->t->data, *d1 = d0 + ggml_nbytes(dg->t);
		const InRange *rb = in_buf.data(), *re = rb;   /* (this buffer's inputs) */
		if (!in_buf.empty()) {
			auto bs = std::lower_bound(in_buf.begin(), in_buf.end(), dg->buf, [](const InRange &r, ggml_backend_buffer_t v) { return r.buf < v; });
			auto be = std::upper_bound(bs, in_buf.end(), dg->buf, [](ggml_backend_buffer_t v, const InRange &r) { return v < r.buf; });
			rb = in_buf.data() + (bs - in_buf.begin()); re = in_buf.data() + (be - in_buf.begin());
		}
		/* (the inputs that begin before the destination ends, back from the last such while one of them ends past its start) */
		const InRange *hi = std::lower_bound(rb, re, d1, [](const InRange &r, const uint8_t *v) { return r.i0 < v; });
		for (const InRange *rp = hi; rp-- > rb && rp->far > d0;) {
			const InRange &ir = *rp;
			if (!(d0 < ir.i1)) continue;
			const InSpec &is = pl->ins[ir.q];
			GT *ig = in_gt[ir.q];
			/* (round 83) the destination is exactly that input's memory, and the result's node comes after every read of the input: a state
			 * updated in place, computed there */
			bool in_place = ir.i0 == d0 && ir.i1 == d1 && ig->layout == o.layout;
			if (in_place) {
				const ggml_tensor *out = cp ? cp->out : o.t;
				in_place = false;
				auto er = std::equal_range(ok_pairs.begin(), ok_pairs.end(), std::make_pair(out, (const ggml_tensor *)nullptr), [](const auto &a, const auto &b) { return a.first < b.first; });
				for (auto e = er.first; e != er.second && !in_place; ++e) in_place = e->second == is.leaf;
			}
			if (!in_place) twice = true;
		}
		if (cp && (twice || cp->out->op != GGML_OP_CONT)) continue;   /* (copied after the run as before; or its copy bound already: a second result of it) */
		if (twice) { unconvert(o); continue; }
		ggml_tensor *b = cp ? cp->out : o.t;
		pl->bind_memory.push_back({ b, dg->t->data, dg->buf, cp != nullptr });
	}
	pl->bind_sig = std::move(sig);
	pl->bind_valid = true;
	}   /* (!bind_hit) */
	std::vector<ggml_tensor *> copied;   /* (widen round 11) copies of inputs made nothing this run */
	for (const Plan::BoundAt &e : pl->bind_memory) {
		restore.push_back({ e.t, { e.t->data, e.t->buffer } });
		e.t->data = e.data; e.t->buffer = e.buf;
		if (e.copy) { e.t->op = GGML_OP_NONE; copied.push_back(e.t); }
	}
	/* views of a leaf bound to other memory this run (a cache written in place): ggml set their address at the first allocation and keeps it; and
	 * views of a leaf bound last run but not this one (round 24: a ggml tensor as the input once, a host tensor the next time: the views still read
	 * the old memory) */
	if (!restore.empty() || !pl->last_bound.empty()) {
		if (pl->views_nodes != ggml_graph_n_nodes(pl->gf)) {   /* (the graph's views by what they view: found when the graph is made or changes) */
			pl->views_of.clear();
			for (int k = 0; k < ggml_graph_n_nodes(pl->gf); k++) { ggml_tensor *t = ggml_graph_node(pl->gf, k); if (t->view_src) pl->views_of[t->view_src].push_back(t); }
			pl->views_nodes = ggml_graph_n_nodes(pl->gf);
		}
		auto follow = [&](ggml_tensor *b) {
			auto it = pl->views_of.find(b);
			if (it != pl->views_of.end()) for (ggml_tensor *t : it->second) { t->data = (char *)b->data + t->view_offs; t->buffer = b->buffer; }
		};
		for (auto &r : restore) follow(r.first);
		for (ggml_tensor *t : pl->last_bound) follow(t);
	}
	auto tr1 = std::chrono::steady_clock::now();
	/* the allocation of the graph's own memory stays from run to run while the same tensors are bound to memory of their own (an allocation walks
	 * every node: about 0.1 ms a run for a few thousand) */
	std::vector<ggml_tensor *> bound;
	for (auto &r : restore) bound.push_back(r.first);
	bool same = pl->allocated && bound == pl->last_bound && pl->alloc->last == pl;
	if (!same) pl->layouts++;
	const bool took_over = pl->alloc->last != pl;
	pl->last_bound = bound;
	pl->allocated = false;
	pl->alloc->last = pl;
	if (!same && !pl->placed_known) {   /* (ggml_gallocr_alloc_graph() places only tensors without memory: after another plan's layout, these again) */
		/* (0.1.0-beta2) and the results computed in their destinations this run, which have memory now but are placed in the graph's on a run
		 * without a destination: left out, such a result kept its place in the shared buffer from that run on, and computed into freed memory
		 * once another plan grew the buffer (CUDA "invalid argument" or a crash in a later read) */
		std::unordered_set<const ggml_tensor *> into(copied.begin(), copied.end());
		for (const OutSpec &o : pl->outs) if (o.t->data && !o.t->view_src && o.t->op != GGML_OP_NONE) for (auto &r : restore) if (r.first == o.t && !r.second.first) into.insert(o.t);
		std::set<ggml_tensor *> seen;
		for (int k = 0; k < ggml_graph_n_nodes(pl->gf); k++) {
			ggml_tensor *t = ggml_graph_node(pl->gf, k);
			for (int j = -1; j < GGML_MAX_SRC; j++) {
				ggml_tensor *x = j < 0 ? t : t->src[j];
				if (x && (!x->data || into.count(x)) && seen.insert(x).second) pl->placed.push_back(x);
			}
		}
		pl->placed_known = true;
	} else if (!same) {
		/* (round 84) not a tensor bound to memory of its own this run (a result computed in its destination, a state in place): cleared, it
		 * was placed in the graph's memory again and computed there, its binding lost (copied out after the run while it stayed an output of
		 * the graph; as ggml's copy into the input's memory, not an output, its memory was reused first: other logits on ggml-vulkan) */
		std::unordered_set<const ggml_tensor *> kept(bound.begin(), bound.end());
		for (ggml_tensor *t : pl->placed) if (!kept.count(t)) { t->data = nullptr; t->buffer = nullptr; }
	}
	/* (0.1.0-beta2) another plan's layout in the shared allocator: this graph's laid out again first. ggml_gallocr_alloc_graph() lays out a
	 * graph again only where it differs from the last one by its nodes' count or sizes (ggml_gallocr_needs_realloc(), by index): a plan of as
	 * many values of the same sizes in another order (a ggml-vulkan or ggml-metal reordering: x + t after t + x) took the other's layout, and
	 * a value got the memory of one still to be read (x + t gave x + x, tests/ggml/shared_alloc_reorder.phpt) */
	/* (round 100) the views of the keys in use laid out whole: what a node needs besides its result is sized from its operands when the graph is
	 * laid out (ggml-cuda's flash attention converts keys and values that are not Float16 into memory after its result), and a layout made at
	 * a short length was kept for the longer ones (same): a Float32 or BFloat16 cache's conversion wrote past it (NaN logits from about 2,300
	 * positions of Llama 3.1 8B with its BFloat16 caches) */
	std::vector<int64_t> cut;
	if (!same) for (LenView &lv : pl->len_views) { cut.push_back(lv.t->ne[lv.axis]); lv.t->ne[lv.axis] = lv.MAX; }
	auto recut = [&] { size_t k = 0; if (!cut.empty()) for (LenView &lv : pl->len_views) lv.t->ne[lv.axis] = cut[k++]; };
	if (!same && took_over && !ggml_gallocr_reserve(pl->alloc->ga, pl->gf)) {
		pl->alloc->last = nullptr;
		recut();
		for (auto &r : restore) { r.first->data = r.second.first; r.first->buffer = r.second.second; }
		for (auto *m : made) if (m) m->deleter(m);
		return fail(SK_E_OUT_OF_MEMORY, "ggml: no memory for the graph's values");
	}
	/* (widen round 11) results computed in their destinations from this run on (a state in place, an optimizer's copies made nothing): the graph's
	 * memory was laid out without them bound (compile() reserves before any run) and ggml's allocator never gives memory back. When this layout
	 * needs much less than the buffer holds, the allocator is made again (as when another plan grows it: the plans sharing it lay out again at
	 * their next run) */
	if (!pl->declared_bound.empty()) {   /* (compiler round 14) the first run: the results declared to be computed in their inputs' memory are, or the
		 * figure measured with them so is not this plan's: measured again as this run binds it */
		bool all = true;
		for (auto &d : pl->declared_bound) { bool is = false; for (auto &r : restore) is |= r.first == d.first; all &= is; }
		pl->declared_bound.clear();
		if (!pairs_changed) pl->declared_order.clear();   /* (the pairs are the run's: the order is the plan's from now on) */
		size_t need = 0;
		if (!all) {
			ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(pl->be));
			if (ga && measure_values(ga, pl->gf, nullptr, nullptr, &need)) pl->compute_bytes = need;
			if (ga) ggml_gallocr_free(ga);
			if (getenv("SKEIN_PLACE_DEBUG") || getenv("SKEIN_GGML_MEMDUMP")) fprintf(stderr, "ggml: results declared to be computed in their inputs' memory were given other destinations: the graph's values laid out again in %.1f MiB\n", need / 1048576.0);
		}
	}
	if (!same && pairs_changed && !copied.empty()) {   /* (only for copies made nothing: the allocator is the device's
		 * plans'; made again for a generator's state in place it laid the other plans out again on each turn, and a project's eviction test counted more) */
		/* (compiler 4) measured with an allocator of its own: ggml_gallocr_reserve_n_size() frees a buffer the graph outgrows and leaves
		 * it NULL, and the shared one, its layout now this graph's, then placed it in no memory at all (a segfault in
		 * ggml_gallocr_alloc_graph(): skein-std's CNN trained with BF16 autocast, after its pooling and relu gradient were fused) */
		size_t have = ggml_gallocr_get_buffer_size(pl->alloc->ga, 0), need = 0;
		ggml_gallocr_t mga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(pl->be));
		const bool measured = mga && measure_values(mga, pl->gf, nullptr, nullptr, &need);
		if (mga) ggml_gallocr_free(mga);
		if (measured && have > need + std::max<size_t>(need / 4, (size_t)1 << 20)) {
			ggml_gallocr_free(pl->alloc->ga);
			pl->alloc->ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(pl->be));
			if (getenv("SKEIN_PLACE_DEBUG") || getenv("SKEIN_GGML_MEMDUMP")) fprintf(stderr, "ggml: the graph's memory made again for results computed in their destinations: %.1f MiB, was %.1f MiB\n", need / 1048576.0, have / 1048576.0);
			pl->compute_bytes = need;
		}
	}
	if (!same && !ggml_gallocr_alloc_graph(pl->alloc->ga, pl->gf)) {
		pl->alloc->last = nullptr;
		recut();
		for (auto &r : restore) { r.first->data = r.second.first; r.first->buffer = r.second.second; }
		for (auto *m : made) if (m) m->deleter(m);
		return fail(SK_E_OUT_OF_MEMORY, "ggml: no memory for the graph's values");
	}
	recut();
	pl->allocated = true;
	for (SlotView &sv : pl->slot_views) {   /* slot pools (attention_kv, take): each row's view at its slot this run */
		const std::vector<int64_t> &ss = row_values(sv.slot_step);
		const int64_t rows = (int64_t)(ggml_nbytes(sv.view->view_src) / sv.stride);
		int64_t b = sv.b;
		if (sv.starts_step >= 0) {   /* (a flat token batch: its first sequence of two or more tokens; none: the first sequence's, its results dropped) */
			const std::vector<int64_t> &sts = row_values(sv.starts_step);
			for (size_t r = 0; r + 1 < sts.size(); r++) if (sts[r + 1] - sts[r] >= 2) { b = (int64_t)r; break; }
		}
		int64_t slot = (int64_t)ss.size() > b ? ss[b] : -rows - 1;
		if (slot < 0) slot += rows;   /* (take(): a negative index counts from the end) */
		if (slot < 0 || slot >= rows) {
			for (auto &r : restore) { r.first->data = r.second.first; r.first->buffer = r.second.second; }
			for (auto *m : made) if (m) m->deleter(m);
			return fail(SK_E_VALUE, "take(): index %lld (row %lld) is out of range for an axis of %lld: not a slot of the pool", ss.size() > (size_t)sv.b ? (long long)ss[sv.b] : -1LL, (long long)sv.b, (long long)rows);
		}
		sv.view->view_offs = (size_t)slot * sv.stride;
		sv.view->data = (char *)sv.view->view_src->data + sv.view->view_offs;
		sv.view->buffer = sv.view->view_src->buffer;
	}
	for (Plan::SlotDep &d : pl->slot_deps) {
		const SlotView &sv = pl->slot_views[d.sv];
		d.t->view_offs = sv.view->view_offs + d.delta;
		d.t->data = (char *)d.t->view_src->data + d.t->view_offs;
		d.t->buffer = d.t->view_src->buffer;
	}
	auto bad_slot = [&](int64_t slot, int64_t b, int64_t rows) {
		for (auto &r : restore) { r.first->data = r.second.first; r.first->buffer = r.second.second; }
		for (auto *m : made) if (m) m->deleter(m);
		return fail(SK_E_VALUE, "take(): index %lld (row %lld) is out of range for an axis of %lld: not a slot of the pool", (long long)slot, (long long)b, (long long)rows);
	};
	for (auto &c : pl->slot_checks) {   /* take(pool, slots) as one get_rows */
		const std::vector<int64_t> &ss = row_values(c.first);
		for (size_t b = 0; b < ss.size(); b++) if (ss[b] < -c.second || ss[b] >= c.second) return bad_slot(ss[b], (int64_t)b, c.second);   /* (negative: from the end) */
	}
	for (auto &c : pl->set_rows_checks) {
		const std::vector<int64_t> &ss = row_values(c.first);
		for (size_t b = 0; b < ss.size(); b++) if (ss[b] < 0 || ss[b] >= c.second) {
			for (auto &r : restore) { r.first->data = r.second.first; r.first->buffer = r.second.second; }
			for (auto *m : made) if (m) m->deleter(m);
			return fail(SK_E_VALUE, "set_rows(): row index %lld (at %zu) is not a row of the pool (0 .. %lld)", (long long)ss[b], b, (long long)(c.second - 1));
		}
	}
	for (auto &c : pl->index_checks) {   /* take()'s indices, in range (after the slot pools' checks, which say more): in host memory, or read back from a
	                                      * ggml tensor (round 74: a placement uploaded a host input before its run, and index 254 of an axis of 5 read 0) */
		const sk_step &s = p->steps[c.first];
		std::vector<int32_t> parts;
		if (s.kind == SK_STEP_OP && s.op == SKOP_CONCAT) parts.assign(s.operands, s.operands + s.noperands); else parts.push_back(c.first);
		for (int32_t k : parts) for (InSpec &is : pl->ins) if (is.step == k) {
			const DLTensor &d = inputs[is.index]->dl_tensor;
			if ((d.dtype.code != kDLInt && d.dtype.code != kDLUInt) || (d.dtype.bits != 8 && d.dtype.bits != 16 && d.dtype.bits != 32 && d.dtype.bits != 64)) continue;
			int64_t vfirst = 0;
			GT *rg = gt_of(inputs[is.index]);
			if (!rg) rg = gt_view_of(inputs[is.index], &vfirst);   /* (compiler 4: rows of one, a pipeline piece's) */
			if (rg && rg->ranged && rg->rlo >= -c.second && rg->rhi < c.second) continue;   /* (round 96) proven by the run that wrote them */
			if (d.device.device_type != kDLCPU && !rg) {
				for (auto &r : restore) { r.first->data = r.second.first; r.first->buffer = r.second.second; }
				for (auto *m : made) if (m) m->deleter(m);
				return fail(SK_E_UNSUPPORTED, "take(): the indices of input %d are in memory ggml cannot read to check them (pass them in host memory)", (int)is.index);
			}
			std::vector<int64_t> x = read_i64s(inputs[is.index]);
			for (size_t q = 0; q < x.size(); q++) if (x[q] < -c.second || x[q] >= c.second) {
				for (auto &r : restore) { r.first->data = r.second.first; r.first->buffer = r.second.second; }
				for (auto *m : made) if (m) m->deleter(m);
				return fail(SK_E_VALUE, "take(): index %lld (element %zu of input %d) is out of range for an axis of %lld", (long long)x[q], q, (int)is.index, (long long)c.second);
			}
		}
	}
	for (auto &c : pl->scalar_checks) {   /* (round 96) indices computed on the host from shapes, scalars and host inputs */
		int64_t x = 0;
		if (!scalar_value(p, pl, c.step, inputs, scalars, x) || (x >= c.lo && x <= c.hi)) continue;
		for (auto &r : restore) { r.first->data = r.second.first; r.first->buffer = r.second.second; }
		for (auto *m : made) if (m) m->deleter(m);
		return fail(SK_E_VALUE, "%s(): an index computed in the graph is out of range for an axis of %lld (index %lld, computed on the host before the run: nothing ran)", c.fn.c_str(), (long long)c.dim, (long long)x);
	}
	for (SlotReset &rs : pl->slot_resets) {   /* the rows of sequences that start in their slot this run, filled in place */
		const std::vector<int64_t> &ss = row_values(rs.slot_step), &xs = row_values(rs.x_step);
		auto sval = [&](int idx, int dt) { const sk_scalar &sc = scalars[idx]; return dt >= 0 && !is_floatish(dt) && dt != SK_FLOAT64 ? (double)sc.i : sc.d; };
		double k = sval(rs.k_scalar, rs.k_dt), fv = sval(rs.fill_scalar, rs.fill_dt);
		size_t rowb = ggml_nbytes(rs.pool) / (size_t)rs.S;
		std::vector<uint8_t> row;
		for (size_t b = 0; b < ss.size() && b < xs.size(); b++) {
			if ((double)xs[b] != k) continue;
			if (ss[b] < 0 || ss[b] >= rs.S) return bad_slot(ss[b], (int64_t)b, rs.S);
			if (fv == 0.0 && !std::signbit(fv)) { ggml_backend_tensor_memset(rs.pool, 0, (size_t)ss[b] * rowb, rowb); continue; }
			if (row.empty()) {
				row.resize(rowb);
				size_t es = ggml_type_size(rs.pool->type), n = rowb / es;
				for (size_t q = 0; q < n; q++) {
					if (rs.pool->type == GGML_TYPE_F32) { float f = (float)fv; memcpy(row.data() + q * 4, &f, 4); }
					else sk_convert(SK_FLOAT64, &fv, 1, rs.pool->type == GGML_TYPE_F16 ? SK_FLOAT16 : SK_BFLOAT16, row.data() + q * 2, 1, 1);   /* (rounded once, not through a Float32) */
				}
			}
			ggml_backend_tensor_set(rs.pool, row.data(), (size_t)ss[b] * rowb, rowb);
		}
	}
	static bool tm = getenv("SKEIN_GGML_TRACE") != nullptr;   /* stderr: the nodes per operation of each large plan, the time of each run */
	if (tm) for (int k = 0; k < ggml_graph_n_nodes(pl->gf); k++) {
		ggml_tensor *t = ggml_graph_node(pl->gf, k);
		for (int j = -1; j < GGML_MAX_SRC; j++) {
			ggml_tensor *x = j < 0 ? t : t->src[j];
			if (x && !x->buffer && !(x->view_src && x->view_src->buffer)) fprintf(stderr, "ggml plugin: node %d %s: %s %s (%s) has no buffer\n", k, ggml_op_desc(t), j < 0 ? "itself" : "src", x->name, ggml_op_desc(x));
		}
	}
	auto t0 = std::chrono::steady_clock::now();
	static std::chrono::steady_clock::time_point last_end;   /* (the trace: the time between the end of a run and the start of the next, the caller's) */
	if (tm) fprintf(stderr, "ggml run at %lld us: since the last %.3f ms, inputs %.3f ms, allocation %.3f ms\n", (long long)(std::chrono::duration_cast<std::chrono::microseconds>(tr0.time_since_epoch()).count()), last_end.time_since_epoch().count() ? std::chrono::duration<double, std::milli>(tr0 - last_end).count() : 0.0,
		std::chrono::duration<double, std::milli>(tr1 - tr0).count(), std::chrono::duration<double, std::milli>(t0 - tr1).count());
	static int exported = 0;
	if (getenv("SKEIN_GGML_EXPORT") && ggml_graph_n_nodes(pl->gf) > 1000 && ++exported == 3) export_graph(pl->gf, getenv("SKEIN_GGML_EXPORT"));
	if (devs[pl->dev].cpu) {   /* (through the registry: the plugin does not link ggml-cpu) */
		typedef void (*set_threads_fn)(ggml_backend_t, int);
		static set_threads_fn set_threads = (set_threads_fn)ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(devs[pl->dev].dev), "ggml_backend_set_n_threads");
		if (set_threads) set_threads(pl->be, pl->threads);
	}
	g_mu.unlock();   /* (the device's lock is held: other devices' runs compute meanwhile) */
	if (pl->delay_us > 0) {   /* (the test hook: a slower device) */
		int64_t rows = 0;   /* (its inputs' first dimensions summed: a batched pass's calls come as inputs of their own) */
		if (pl->delay_row_us > 0 && inputs) for (const InSpec &is : pl->ins) { const DLManagedTensorVersioned *t = inputs[is.index]; if (t && t->dl_tensor.ndim > 0) rows += t->dl_tensor.shape[0]; }
		std::this_thread::sleep_for(std::chrono::microseconds(pl->delay_us + rows * pl->delay_row_us));
	}
	ggml_status gs = GGML_STATUS_SUCCESS;
	bool host_ops = pl->own_ops;   /* (own operations that read on the host: the uploads done first) */
#ifdef SKEIN_GGML_CUDA_KERNELS
	if (pl->own_ops && devs[pl->dev].cuda && !g_no_run_graphs) { if (pl->rg_ok < 0) pl->rg_ok = pl->op_prof ? 0 : run_capturable(pl); host_ops = !pl->rg_ok; }
#endif
	bool defer = may_defer && devs[pl->dev].cuda && (!pl->bad_index || std::none_of(made.begin(), made.end(), [](DLManagedTensorVersioned *m) { return m != nullptr; })) && !host_ops && borrowed.b.empty() && !pl->host_results;   /* (ggml-cuda: one stream, its events; ggml-vulkan's
	                                                                                                                * compute keeps state of the graph until its wait) */
	for (size_t k = 0; k < pl->outs.size() && defer; k++) {
		GT *dg = outputs[k] ? gt_of(outputs[k]) : nullptr;
		if (outputs[k] && (!dg || dg->dev != pl->dev || ggml_nbytes(dg->t) != ggml_nbytes(pl->outs[k].t))) defer = false;
	}
	GT *guard = nullptr;   /* (a deferred run of a guarded plan: its flags copied on the device, read later) */
	if (defer && pl->bad_index) {
		const int64_t n = ggml_nelements(pl->bad_index);
		if (!(guard = gt_new(pl->dev, SK_FLOAT32, 1, &n))) defer = false;
	}
	if (host_ops) xf.finish();
	else for (OutSpec &o : pl->outs) if (o.into && o.t->src[1] == o.into) { o.into->data = o.t->data; o.into->buffer = o.t->buffer; }   /* (the copy's view: where the node computes this run) */
	for (Plan::Baked &b : pl->baked) {   /* (cleanup 11) a weight made on the host from a device tensor that was written since: made again, where the plan keeps it */
		bool stale = false;
		for (auto &sv : b.srcs) {
			bool live;
			{ std::lock_guard<std::mutex> lk(gt_mu); live = gt_live.count(sv.first) > 0; }
			if (live && sv.first->wver != sv.second) stale = true;
		}
		if (!stale || !b.w->buffer) continue;
		HostFill fill;
		std::vector<GT *> srcs;
		{ std::lock_guard<std::mutex> bk(bake_mu); auto it = bake_reg.find(b.key); if (it != bake_reg.end()) { fill = it->second.fill; srcs = it->second.srcs; } }
		if (!fill) continue;
		for (GT *g : srcs) {   /* (the host copy the fill reads, read again in place: the fill names it by address) */
			bool live;
			{ std::lock_guard<std::mutex> lk(gt_mu); live = gt_live.count(g) > 0; }
			if (!live || !g->host) continue;
			gt_wait_w(g);
			if (g->away) gt_home(g);
			if (g->layout != LAYOUT_PLAIN) { gt_wait(g); heads_transpose(g->t, g->dev); g->layout = LAYOUT_PLAIN; }
			get_held(g->t, g->dt, g->host->data(), last_dim(g->m.dl_tensor), g->dev);
		}
		HostBytes hb(ggml_nbytes(b.w));
		fill(hb.data());
		ggml_backend_tensor_set(b.w, hb.data(), 0, hb.size());
		bake_fills++;
		pl->refilled++;
		for (auto &sv : b.srcs) sv.second = sv.first->wver;
	}
	for (Plan::DevParam &d : pl->dev_params) {   /* (0.1.0-beta2) a captured device tensor written since the plan copied it: copied again */
		bool live;
		{ std::lock_guard<std::mutex> lk(gt_mu); live = gt_live.count(d.g) > 0; }
		if (!live || d.g->wver == d.ver) continue;
		gt_wait_w(d.g);
		if (d.g->dev == pl->dev) ggml_backend_tensor_copy(d.g->t, d.w);
		else {
			if (d.g->away) gt_home(d.g);
			HostBytes hb(ggml_nbytes(d.w));
			ggml_backend_tensor_get(d.g->t, hb.data(), 0, ggml_nbytes(d.w));
			ggml_backend_tensor_set(d.w, hb.data(), 0, ggml_nbytes(d.w));
		}
		d.ver = d.g->wver;
	}
	auto compute = [&](bool capturing) { return pl->own_ops ? compute_own_ops(pl, capturing) : compute_part(pl, pl->gf); };
	uint64_t used0 = temp_mark(pl);   /* (cleanup 3) what the device's temporaries grow by in this run (temp_grew() below) */
	bool done = false;   /* (after the uploads, before the reads: in the backend's order) */
#ifdef SKEIN_GGML_CUDA_KERNELS
	if ((g_run_graphs || (pl->own_ops && pl->run_graph && !g_no_run_graphs)) && devs[pl->dev].cuda) {   /* (round 88) the run as one CUDA graph: replayed while its key is the same; a run
		                                       * of a new key computed directly, then captured the next time (ggml's pools warm, as ggml's own warm-up). (round 91) Also,
		                                       * without SKEIN_GGML_RUN_GRAPHS, a plan with own nodes (each cuts ggml's graph into one more part, a launch each), ggml's own
		                                       * graphs off for its parts only */
		if (pl->rg_ok < 0) pl->rg_ok = pl->op_prof ? 0 : run_capturable(pl);   /* (op_prof: node by node, nothing to capture) */
		pl->ggml_graphs_off = pl->rg_ok != 0 || pl->rg_fails > 0;   /* (op_prof: ggml's own graphs stay on, as its parts are single nodes now; ternary round 11: after a graph that failed, ggml's own would fail the same way) */
		if (pl->rg_ok) {
			const uint64_t key = run_key(pl->gf);
			if (pl->rg_last && key != pl->rg_last) pl->rg_misses++;
			pl->rg_last = key;
			const int hit = pl->rg_find(key);
			if (hit >= 0) {
				done = skein_graph_launch(pl->be, pl->rg_exec[hit]) == 0;
				if (done && !pl->tp_colls.empty()) tp_arrive(pl->tp_colls.front(), (int64_t)pl->tp_colls.size(), false);   /* (its collectives count as reached: the peers' direct launches wait for them) */
				pl->rg_stamp = ++graph_clock;
				pl->rg_used[hit] = pl->rg_stamp;
				if (done) pl->rg_replays++;
			} else if (pl->rg_was_seen(key) && (!graph_make_room(pl) || !graph_room(pl))) {
				pl->graph_skips++;   /* (ternary round 11) not the memory to make its graph now: computed directly, captured at a later run when there is */
			} else if (pl->rg_was_seen(key) && skein_capture_begin(pl->be) == 0) {
				/* (a key whose graph was let go to make room and is wanted again: the loop's period is longer than the capacity, which grows to it) */
				auto ev = std::find(pl->rg_evicted.begin(), pl->rg_evicted.end(), key);
				if (ev != pl->rg_evicted.end()) { pl->rg_evicted.erase(ev); if (pl->rg_cap < 8) pl->rg_cap++; }
				size_t q;
				if (pl->rg_exec.size() < pl->rg_cap) { q = pl->rg_exec.size(); pl->rg_exec.push_back(nullptr); pl->rg_key.push_back(0); pl->rg_used.push_back(0); }
				else { q = (size_t)(std::min_element(pl->rg_used.begin(), pl->rg_used.end()) - pl->rg_used.begin()); pl->rg_evicted.push_back(pl->rg_key[q]); if (pl->rg_evicted.size() > 8) pl->rg_evicted.erase(pl->rg_evicted.begin()); }
				if (used0 == UINT64_MAX) used0 = proc_used(pl->dev);   /* (cleanup 3: what making the graph takes, at any run) */
				ggml_status cs = compute(true);
				size_t took = 0;
				skein_graph_fail_next = pl->graph_test < 0 && pl->rg_captures + pl->rg_fails + 1 >= -pl->graph_test;
				skein_graph_bytes_seen = tm ? &took : nullptr;
				const int ce = skein_capture_end(pl->be, cs == GGML_STATUS_SUCCESS, &pl->rg_exec[q]);
				skein_graph_bytes_seen = nullptr;
				if (tm && ce == 0) fprintf(stderr, "ggml run graph: %d nodes, %.2f MiB of device memory to make it (%.0f bytes a node)\n", ggml_graph_n_nodes(pl->gf), took / 1048576.0, (double)took / std::max(1, ggml_graph_n_nodes(pl->gf)));
				if (ce == 0 && skein_graph_launch(pl->be, pl->rg_exec[q]) == 0) { pl->rg_key[q] = key; pl->rg_captures++; pl->rg_stamp = ++graph_clock; pl->rg_used[q] = pl->rg_stamp; done = true; if (!pl->tp_colls.empty()) tp_arrive(pl->tp_colls.front(), (int64_t)pl->tp_colls.size(), false); }
				else {
					if (!pl->rg_exec[q]) { pl->rg_exec.erase(pl->rg_exec.begin() + q); pl->rg_key.erase(pl->rg_key.begin() + q); pl->rg_used.erase(pl->rg_used.begin() + q); }
					else pl->rg_key[q] = 0;
					if (ce == 2) {   /* (ternary round 11, issue #6) the device's memory ran out making it: the run computed directly, with no CUDA graph (ggml's
						               * own would run out the same way, and ggml aborts the process then); captured again when there is room, three times at most */
						pl->ggml_graphs_off = true;
						if (++pl->rg_fails >= 3) rg_off(pl);
					}
					else { rg_off(pl); pl->ggml_graphs_off = pl->rg_fails > 0; }   /* (computed directly below, from now on, with ggml's graphs) */
				}
			} else { for (int z = 7; z > 0; z--) pl->rg_seen[z] = pl->rg_seen[z - 1]; pl->rg_seen[0] = key; }
		}
	}
#endif
#ifdef SKEIN_GGML_CUDA_KERNELS
	/* (ternary round 11, issue #6) ggml-cuda makes a CUDA graph of its own for a part it has not seen (or whose graph changed), and aborts the process
	 * when the device's memory runs out making it: its graphs off for this run where the device has not the memory for one */
	if (!done && devs[pl->dev].cuda && !g_run_graphs && !pl->ggml_graphs_off) {
		const bool was = pl->ggml_short;
		/* (compiler round 3) the device's free memory is read only at a run where ggml-cuda may make a graph: it makes one at the second run in a row
		 * with the same properties (its warm-up; run_key() is what it compares) and only launches it from then on. Reading the memory at every run
		 * (cudaMemGetInfo) cost about 1 ms a run of every plan without a node of the plugin's own, whatever it computed (tanh of 576 elements: 980 us,
		 * 45 us without) */
		const uint64_t gk = run_key(pl->gf);
		pl->gg_same = gk == pl->gg_key && !was ? std::min(pl->gg_same + 1, 2) : 0;
		pl->gg_key = gk;
		if (pl->gg_same < 2) { pl->ggml_short = !graph_room(pl); pl->mem_reads++; if (used0 == UINT64_MAX) used0 = proc_used(pl->dev); }   /* (cleanup 3: a run where ggml may make a graph) */
		if (pl->ggml_short) pl->graph_skips++;
		if (!pl->own_ops && (pl->ggml_short || was) && ggml_graph_n_nodes(pl->gf) > 0) skein_ggml_graph_off(pl->be, ggml_graph_node(pl->gf, 0), pl->ggml_short);
	}
#endif
	if (!done) gs = compute(false);
	temp_grew(pl, used0);
	xf.pending = true;
	std::vector<float> nb;   /* the indices out of range, read with the run's wait */
	if (guard && gs == GGML_STATUS_SUCCESS) xf.copy(pl->bad_index, guard->t);
	else if (pl->bad_index && gs == GGML_STATUS_SUCCESS) { nb.resize((size_t)ggml_nelements(pl->bad_index)); xf.get_held(pl->bad_index, SK_FLOAT32, nb.data(), 1, false); }
	if (!defer) xf.finish();   /* the run's wait, with the device's lock free (none for a deferred run: no guard to read back) */
	g_mu.lock();
	static std::set<const Plan *> traced;   /* (each large plan once: ternary round 10, a batched pass's plan after the prefill's) */
	static const int trace_nodes = getenv("SKEIN_GGML_TRACE_NODES") ? atoi(getenv("SKEIN_GGML_TRACE_NODES")) : 300;   /* (the plans traced: of more nodes than that) */
	if (tm && ggml_graph_n_nodes(pl->gf) > trace_nodes && traced.insert(pl).second) {
		fprintf(stderr, "node plan %p: %d nodes\n", (void *)pl, ggml_graph_n_nodes(pl->gf));
		std::map<std::string, int> h;
		for (int k = 0; k < ggml_graph_n_nodes(pl->gf); k++) { ggml_tensor *t = ggml_graph_node(pl->gf, k); h[std::string(ggml_op_desc(t)) + " " + ggml_type_name(t->type)]++; }
		for (auto &e : h) fprintf(stderr, "node %5d %s\n", e.second, e.first.c_str());
		std::map<std::string, int> cp;   /* the copies: from what, of what type to what */
		for (int k = 0; k < ggml_graph_n_nodes(pl->gf); k++) { ggml_tensor *t = ggml_graph_node(pl->gf, k); if (t->op != GGML_OP_CPY && t->op != GGML_OP_CONT) continue; ggml_tensor *s0 = t->src[0]; while (s0 && (s0->op == GGML_OP_RESHAPE || s0->op == GGML_OP_VIEW || s0->op == GGML_OP_PERMUTE)) s0 = s0->src[0]; cp[std::string(ggml_op_desc(t)) + " " + ggml_type_name(t->src[0]->type) + "->" + ggml_type_name(t->type) + " of " + (s0 ? ggml_op_desc(s0) : "?")]++; }
		for (auto &e : cp) fprintf(stderr, "copy %5d %s\n", e.second, e.first.c_str());
		std::map<const ggml_tensor *, std::string> users;   /* (ternary round 10) each copy of a view: its shape, strides and who reads the copy */
		for (int k = 0; k < ggml_graph_n_nodes(pl->gf); k++) { ggml_tensor *t = ggml_graph_node(pl->gf, k); for (int j = 0; j < GGML_MAX_SRC; j++) if (t->src[j]) { const ggml_tensor *u = t->src[j]; while (u->op == GGML_OP_RESHAPE || u->op == GGML_OP_VIEW) u = u->src[0]; users[u] += std::string(" ") + ggml_op_desc(t); } }
		std::map<std::string, int> cv;
		for (int k = 0; k < ggml_graph_n_nodes(pl->gf); k++) {
			ggml_tensor *t = ggml_graph_node(pl->gf, k);
			if ((t->op != GGML_OP_CPY && t->op != GGML_OP_CONT) || !t->src[0]->view_src) continue;
			const ggml_tensor *a = t->src[0];
			char b[512]; snprintf(b, sizeof b, "%s ne %lld,%lld,%lld,%lld nb %zu,%zu,%zu,%zu of %s -> %s", ggml_op_desc(t), (long long)a->ne[0], (long long)a->ne[1], (long long)a->ne[2], (long long)a->ne[3], a->nb[0], a->nb[1], a->nb[2], a->nb[3], ggml_op_desc(a->view_src), users[t].c_str());
			cv[b]++;
		}
		for (auto &e : cv) fprintf(stderr, "copyview %5d %s\n", e.second, e.first.c_str());
	}
	if (tm) for (OutSpec &o : pl->outs) if (o.t->type == GGML_TYPE_I32 && ggml_nelements(o.t) == 1) { int32_t v = 0; ggml_backend_tensor_get(o.t, &v, 0, 4); fprintf(stderr, "ggml output (step %d): %d\n", o.step, v); }
	if (tm) fprintf(stderr, "ggml compute %.3f ms (%d nodes; %lld parts launched by ggml, %.3f ms of the host's time in them)\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), ggml_graph_n_nodes(pl->gf),
	                (long long)pl->part_n, pl->part_ns / 1e6);
	pl->part_n = pl->part_ns = 0;
	sk_status st = gs == GGML_STATUS_SUCCESS ? SK_OK : fail(SK_E_BACKEND, "ggml: the graph failed (%d)", (int)gs);
	if (!pl->tp_colls.empty()) {   /* (tp round 3) a collective that stopped: a device of the group never arrived (the run's results are not valid) */
		char m[300];
		if (tp_group_error(pl->tp_colls.front().id, m, sizeof m)) st = fail(SK_E_DEVICE, "tensor-parallel run failed: %s", m);
	}
	if (st == SK_OK && pl->bad_index && !guard) {   /* indices out of range (clamped for the kernels): an error, the results not given */
		for (size_t k = 0; k < nb.size(); k++) if (nb[k] != 0) {
			size_t use = pl->bad_index_what[k].use;
			double n = 0;
			for (size_t q = k; q < nb.size() && pl->bad_index_what[q].use == use; q++) n += pl->bad_index_what[q].count ? nb[q] : nb[q] != 0;
			if (pl->bad_index_msg[use] == SK_MSG_MODULO_BY_ZERO) st = fail(SK_E_VALUE, "%s", SK_MSG_MODULO_BY_ZERO);   /* (ext-buffers' wording, as every backend) */
			else st = fail(SK_E_VALUE, "%s (%.0f of them); this run's results are not valid", pl->bad_index_msg[use].c_str(), n);
			break;
		}
	}
	auto tr2 = std::chrono::steady_clock::now();
	/* results. Those that are views of an input first (round 83: a row of the old state read as a result, copied out after another result,
	 * the new state, had been copied into the same memory: it gave the new state's row) */
	size_t cur_k = 0;
	auto set_range = [&](GT *g) {   /* (round 96) what the plan proves of output cur_k, for a later run that takes rows by it */
		const OutSpec &o = pl->outs[cur_k];
		g->ranged = o.ranged && (o.range_k < 0 || (scalars && scalars[o.range_k].i == o.rhi + 1));
		g->rlo = o.rlo; g->rhi = o.rhi;
	};
	if (!pl->res_order_made) {   /* (fixed with the plan: made once) */
		std::unordered_set<const ggml_tensor *> leaves;   /* (perf2: looked up, not searched for: 2 x 461 x 461 of a Trainer's step, 0.4 ms) */
		for (const InSpec &is : pl->ins) leaves.insert(is.leaf);
		for (int pass = 0; pass < 2; pass++)
			for (size_t k = 0; k < pl->outs.size(); k++) {
				const ggml_tensor *r = pl->outs[k].t->view_src ? pl->outs[k].t->view_src : pl->outs[k].t;
				const bool of_input = leaves.count(r) != 0;
				if (of_input == (pass == 0)) pl->res_order.push_back((uint32_t)k);
			}
		pl->res_order_made = true;
	}
	const std::vector<uint32_t> &order = pl->res_order;
	for (size_t kk = 0; kk < order.size() && st == SK_OK; kk++) {
		const size_t k = order[kk];
		cur_k = k;
		OutSpec &o = pl->outs[k];
		const sk_step &s = p->steps[o.step];
		DLManagedTensorVersioned *dst = outputs[k];
		if (o.alias_input >= 0) {   /* written in place into the bound memory */
			if (o.alias_input < (int)pl->ins.size() && inputs) gt_written(gt_of(inputs[pl->ins[o.alias_input].index]));   /* (its values changed) */
			if (made[k] && dst) {   /* a destination in host memory (round 46: it was left as it was, and the new device tensor handed back
			                         * instead, which computeInto() drops: a slot pool in host memory, as the Generator keeps it with unified
			                         * memory (Apple), never advanced) */
				GT *mg = gt_of(made[k]);
				if (dst->dl_tensor.device.device_type != kDLCPU || !contiguous(dst->dl_tensor)) { st = fail(SK_E_UNSUPPORTED, "ggml: a destination in memory it cannot write"); break; }
				uint8_t *d = (uint8_t *)dst->dl_tensor.data + dst->dl_tensor.byte_offset;
				xf.get_held(mg->t, s.dtype, d, s.ndim ? s.dims[s.ndim - 1] : 1, mg->layout == LAYOUT_HEADS_T);
				continue;   /* (made[k] freed below) */
			}
			if (made[k]) { outputs[k] = made[k]; made[k] = nullptr; }
			continue;
		}
		GT *dg = gt_of(dst);
		if (dg && dg->dev == pl->dev && ggml_nbytes(dg->t) == ggml_nbytes(o.t)) {
			if (!same_memory(dg->t, o.t)) xf.copy(o.t, dg->t);
			gt_written(dg);   /* (a destination: its values changed) */
			dg->layout = o.layout;
			dg->zero = o.zero;
			set_range(dg);
			continue;
		}
		if (dst && dst->dl_tensor.device.device_type == kDLCPU && contiguous(dst->dl_tensor)) {
			uint8_t *d = (uint8_t *)dst->dl_tensor.data + dst->dl_tensor.byte_offset;
			xf.get_held(o.t, s.dtype, d, s.ndim ? s.dims[s.ndim - 1] : 1, o.layout == LAYOUT_HEADS_T);
			continue;
		}
		int64_t first = 0;
		if (GT *pg = dst && !dg ? gt_view_of(dst, &first) : nullptr) {
			/* (round 103) rows of a device tensor (a pipeline's piece of a call writes its rows of the call's results: generateBatch() of 16 rows on
			 * ggml-cuda, in pieces of 8, fell back to the reference backend, which cannot decompose gated_delta_rule without its sizes) */
			if (pg->dev == pl->dev && o.layout == LAYOUT_PLAIN && o.t->type == pg->t->type && ggml_is_contiguous(o.t) && numel(dst->dl_tensor) == ggml_nelements(o.t)) {
				ggml_tensor v = *pg->t;
				v.data = (uint8_t *)pg->t->data + (size_t)first * ggml_type_size(o.t->type);
				for (int a = 0; a < GGML_MAX_DIMS; a++) { v.ne[a] = o.t->ne[a]; v.nb[a] = o.t->nb[a]; }
				v.view_src = nullptr; v.view_offs = 0;
				xf.copy(o.t, &v);
				const bool had = pg->ranged;
				gt_written(pg);
				{   /* (compiler 4) its rows' values lie in the output's proven range, the others in what the tensor had: the union (a generateBatch() of 20
					 * rows in pieces of 8: the next step's pieces took their token rows from it, and ggml could not check them in device memory) */
					const bool proven = o.ranged && (o.range_k < 0 || (scalars && scalars[o.range_k].i == o.rhi + 1));
					if (had && proven) { pg->ranged = true; pg->rlo = std::min(pg->rlo, o.rlo); pg->rhi = std::max(pg->rhi, o.rhi); }
				}
				continue;
			}
		}
		if (dst) { st = fail(SK_E_UNSUPPORTED, "ggml: a destination in memory it cannot write"); break; }
		if (pl->host_results) {   /* (option host_results: a stage of a pipeline hands its results on through host memory, read here on the device's worker) */
			struct HostR { DLManagedTensorVersioned m; int64_t shape[SK_MAX_NDIM], strides[SK_MAX_NDIM]; void *mem; };
			HostR *h = new HostR();
			for (int a = 0; a < s.ndim; a++) h->shape[a] = s.dims[a];
			const size_t laid = (size_t)packed_strides(s.dtype, s.ndim, h->shape, h->strides);   /* (0.1.0-beta2: packed rows start on a byte) */
			h->m.dl_tensor.strides = h->strides;
			h->mem = calloc(1, std::max(ggml_nbytes(o.t), laid) + 1);   /* (zeroed: a packed row's padding is 0) */
			xf.get_held(o.t, s.dtype, h->mem, s.ndim ? s.dims[s.ndim - 1] : 1, o.layout == LAYOUT_HEADS_T);
			sk_dtype_to_dlpack((sk_dtype)s.dtype, &h->m.dl_tensor.dtype);
			h->m.version.major = DLPACK_MAJOR_VERSION;
			h->m.version.minor = DLPACK_MINOR_VERSION;
			h->m.dl_tensor.data = h->mem;
			h->m.dl_tensor.device = { kDLCPU, 0 };
			h->m.dl_tensor.ndim = s.ndim;
			h->m.dl_tensor.shape = h->shape;
			h->m.manager_ctx = h;
			h->m.deleter = [](DLManagedTensorVersioned *m) { HostR *x = (HostR *)m->manager_ctx; free(x->mem); delete x; };
			outputs[k] = &h->m;
			continue;
		}
		GT *n = gt_new(pl->dev, s.dtype, s.ndim, s.dims);
		if (!n) { st = fail(SK_E_OUT_OF_MEMORY, "ggml: no memory for a result"); break; }
		xf.copy(o.t, n->t);
		n->layout = o.layout;
		set_range(n);
		outputs[k] = &n->m;
	}
	pl->last_reads = xf.nreads;
	for (size_t k = 0; k < made.size() && defer; k++) defer = !made[k];
	if (defer && st == SK_OK) {   /* (round 96) queued: the event of the run on every device tensor it reads or writes, no wait */
		auto ev = std::make_shared<GEv>();
		ev->e = ggml_backend_event_new(ggml_backend_get_device(pl->be));
		if (ev->e) {
			ggml_backend_event_record(ev->e, pl->be);
			for (InSpec &is : pl->ins) if (GT *g = gt_of(inputs[is.index])) g->ev_r = ev;
			for (GT *g : pl->pinned) g->ev_r = ev;   /* (cleanup 10) weights read in place: a write waits for this run) */
			if (guard && !pl->box) { pl->box = std::make_shared<GuardBox>(); pl->box->nel = ggml_nelements(pl->bad_index); for (const Plan::BadAt &w : pl->bad_index_what) pl->box->what.push_back({ w.use, w.count }); pl->box->msgs = pl->bad_index_msg; }
			for (size_t k = 0; k < pl->outs.size(); k++) if (GT *g = gt_of(outputs[k])) { g->ev = ev; if (pl->box) { g->box = pl->box; g->owner = cur_owner(); } }
			if (guard) {
				ev->box = pl->box;
				{ std::lock_guard<std::mutex> l(pl->box->mu); pl->box->items.push_back({ guard, ev, (uint64_t)pl->nruns + 1, cur_owner() }); }
				guard = nullptr;
			}
			xf.pending = false;
			xf.keep.clear();
		}
	}
	xf.finish();   /* (the results' copies done: before the tensors they read from go) */
	if (guard) guard->m.deleter(&guard->m);   /* (a deferred run that was not queued: its flags are of no use) */
	for (auto &r : restore) { r.first->data = r.second.first; r.first->buffer = r.second.second; }
	for (auto *m : made) if (m) m->deleter(m);
	{
		auto te = std::chrono::steady_clock::now();
		pl->io_ns += std::chrono::duration_cast<std::chrono::nanoseconds>((tr1 - tr0) + (te - tr2)).count();
		pl->all_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(te - tr0).count();
		pl->nruns++;
		if (pl->pf && !pl->pf_started) { pl->pf_started = true; read_ahead_async(pl->pf, pl->pf_maps); }   /* (archs round 12) after the first run: its own reads of the disk go first */
	}
	if (tm) last_end = std::chrono::steady_clock::now();
	if (tm) {
		timespec cpu1; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu1);
		fprintf(stderr, "ggml run (%s, delay %lld us): results %.3f ms; the run %.3f ms, of it CPU %.3f ms\n", devs[pl->dev].name.c_str(), (long long)pl->delay_us, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr2).count(),
			std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count(), (cpu1.tv_sec - cpu0.tv_sec) * 1e3 + (cpu1.tv_nsec - cpu0.tv_nsec) * 1e-6);
	}
	return st;
}

sk_status oom(const Plan *pl, const char *what, uint64_t more);

/* (issue #6) a run whose device memory ran out inside ggml-cuda (its pool of temporary memory growing: cuMemCreate, cudaMalloc; its CUDA graphs) is
 * an out of memory error of the plan, not an abort of the process: ggml-cuda's CUDA_CHECK logs "CUDA error: out of memory" and aborts, and the abort
 * callback throws instead while a run is on the stack. The failed allocation left ggml's pool as it was. The caller sees DoesNotFitException (or
 * the program is placed again with what is free now: g_device_memory()) */
sk_status run_plan(Plan *pl, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs, bool may_defer = false)
{
	tl_running = true; tl_cuda_oom = false;
#ifdef SKEIN_GGML_CUDA_KERNELS
	skein_dev_oom_take();
#endif
	try {
		sk_status st = run_plan_raw(pl, inputs, scalars, outputs, may_defer);
		tl_running = false;
#ifdef SKEIN_GGML_CUDA_KERNELS   /* (compiler 4) an own kernel found no device memory for its scratch or its cuBLAS handle: out of memory, not "the graph failed" */
		if (skein_dev_oom_take() && st != SK_OK) return oom(pl, "the scratch memory of its own kernels");
#endif
		return st;
	} catch (const GgmlRefused &) {
		tl_running = false;
		tl_cuda_oom = false;
		return oom(pl, "a run's temporary memory");
	}
}

/* ---- the backend ---- */

sk_status g_devices(void *, const sk_backend_device **out, size_t *count)
{
	*out = dev_list.data();
	*count = dev_list.size();
	return SK_OK;
}

int option_device(const char *const *options, size_t n)
{
	for (size_t i = 0; i < n; i++) {
		if (strncmp(options[i], "device=", 7)) continue;
		std::string v = options[i] + 7;
		if (v.size() >= 2 && v[0] == '"') v = v.substr(1, v.size() - 2);
		int d = dev_by_name(v.c_str());
		if (d >= 0) return d;
		std::string names;
		for (size_t k = 0; k < devs.size(); k++) names += (k ? ", " : "") + devs[k].name;
		fail(SK_E_DEVICE, "ggml: there is no device '%s' (the devices: %s)", v.c_str(), names.c_str());
		return -2;   /* (a device option that names none: an error, not another device) */
	}
	return -1;
}

/* the devices in the order a program without a device option tries them: the GPUs with floating-point quantised products (Vulkan, Metal)
 * first, then the others in ggml's order */
std::vector<int> preferred_devs()
{
	std::vector<int> o;
	for (size_t i = 0; i < devs.size(); i++) if (devs[i].float_qmm && devs[i].start_error.empty()) o.push_back((int)i);   /* (compiler 4: not one that did not start) */
	for (size_t i = 0; i < devs.size(); i++) if (!devs[i].float_qmm && devs[i].start_error.empty()) o.push_back((int)i);
	return o;
}

/* the first device that runs the program; when none does, the preferred one, its reason in why and *ok false. -1 without devices */
int device_for(const sk_program *p, char *why, size_t whylen, bool *ok = nullptr)
{
	int first = -1;
	if (ok) *ok = false;
	std::vector<int> order = preferred_devs();
	if (int pd = p->device ? dev_by_name(p->device) : -1; pd >= 0) {   /* (compiler round 2) the device the program is for first: its reason is the one told */
		order.erase(std::remove(order.begin(), order.end(), pd), order.end());
		order.insert(order.begin(), pd);
	}
	for (int d : order) {
		Plan pl;
		pl.dev = d;
		char w[400] = "";
		if (translate(&pl, p, true, w, sizeof w)) { if (ok) *ok = true; return d; }
		if (first < 0) { first = d; snprintf(why, whylen, "%s", w); }
	}
	return first;
}

/* (no device options here: a program is supported when one of the devices runs it. ggml-metal lacks kernels that ggml-cpu has, SOFT_MAX_BACK,
 * GET_ROWS_BACK, front padding: asking only the default device refused them on ggml-cpu too) */
bool g_supports(void *, const sk_program *p, char *why, size_t whylen)
{
	if (devs.empty()) { snprintf(why, whylen, "no ggml device"); return false; }
	bool ok;
	device_for(p, why, whylen, &ok);
	return ok;
}

/* the graph's nodes in the order of four that needs the least memory (ggml's allocator measures each; the graph keeps its nodes):
 * - as built: the program's results expanded one after another, ggml ordering the nodes depth first from each. A training step's first result
 *   (a weight of the first layer, updated) pulls in the whole backward pass, and every other gradient waits, alive, until its own update comes;
 * - as made: the order the program was written in (sk_step.made; within a step, the order its tensors were made): each gradient used by
 *   its update right away, and a checkpointed layer computed again in the backward pass right where its gradients need it;
 * - as the program's steps are: each step's operands before it, depth first from the results (round 42's order; for some graphs, Qwen3-0.6B's
 *   training step, it is the smallest: 6.1 GB of values where the written order takes 7.4);
 * - late: each node made just before its first reader, the operand with the shortest chain behind it first (it suits a step without
 *   checkpointing: the activations of the forward pass are freed in the order the backward pass is done with them).
 * (An order changes which neighbouring kernels a backend fuses: ggml-vulkan's AdamW gradients in tests/ggml/grad.phpt moved from 5e-3 of the
 * reference to 5.8e-3, within the 1e-2 README-PHP.md gives for the GPUs' gradients.)
 * Sets compute_bytes; false: no order fits ggml's allocator */
/* (ternary round 2) the uses of every value counted again from the graph's nodes as they are, the views that keep tensors allocated for a fused
 * kernel not counted (they read nothing). ggml counts them as readers when the graph is expanded again in another order (order_for_memory), and
 * a fusion needs its intermediates read only inside it: ggml-cuda's MMQ of the gate and up products with their GLU (Llama 3.1 8B's prefill
 * ran all 32 GLUs as kernels of their own, 3.3 ms, their products counted twice) */
void recount_uses(Plan *pl, ggml_cgraph *gf)
{
	auto slot = [&](const ggml_tensor *t) -> int32_t * {
		size_t h = ggml_hash_find(&gf->visited_hash_set, t);
		return h != GGML_HASHSET_FULL && ggml_bitset_get(gf->visited_hash_set.used, h) ? &gf->use_counts[h] : nullptr;
	};
	for (int i = 0; i < gf->n_nodes; i++)
		for (int k = -1; k < GGML_MAX_SRC; k++)
			if (ggml_tensor *t = k < 0 ? gf->nodes[i] : gf->nodes[i]->src[k]) if (int32_t *c = slot(t)) *c = 0;
	for (int i = 0; i < gf->n_nodes; i++) {
		if (pl->keep_views.count(gf->nodes[i])) continue;
		for (int k = 0; k < GGML_MAX_SRC; k++)
			if (ggml_tensor *t = gf->nodes[i]->src[k]) if (int32_t *c = slot(t)) (*c)++;
	}
}
/* the backend's own reordering of the graph (graph_optimize). Since ggml 1.0 the backend also asks for tensors to stay allocated until a node
 * (a fused kernel there reads them: ggml-cuda's gate + up + GLU product of MMQ): as ggml_backend_sched does, an empty view after that node
 * takes them as sources, so the allocator frees them only after it. Where the graph has no room for those nodes, the tensors are kept as outputs.
 * The view goes after that node and after every tensor it keeps: ggml-metal matches its fusions by the operations of consecutive nodes alone
 * (ggml_metal_fusion_add_alloc_deps), so two neighbouring ADDs that do not read each other ask that the first's operands live until the
 * second, which its reordering then moves ahead of them (the gradient of tanh gelu). A view placed after that node read tensors made after
 * it, and order_for_memory()'s expansion of the graph in that order made ggml abort (ggml_build_forward_expand: the last node added was not
 * the view, its sources were) */
void optimize_graph(Plan *pl, ggml_cgraph *gf)
{
#ifdef SKEIN_GGML_PREC_ACC
	/* (ggml 1.0) a device whose block-quantised products multiply in floating point (Dev::float_qmm) is told so per product: its activation
	 * may be Float16, not quantised. ggml 1.0's ggml-vulkan may quantise it to Q8_1 in its batched products where the device has integer dot
	 * products and the product does not say otherwise (GGML_VK_DISABLE_MMVQ covers only its matrix-vector products) */
	if (pl->dev >= 0 && devs[pl->dev].float_qmm)
		for (int i = 0; i < gf->n_nodes; i++) {
			ggml_tensor *n = gf->nodes[i];
			if ((n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID) && ggml_is_quantized(n->src[0]->type) && ggml_prec_get_src(n, 1) == GGML_PREC_UNDEFINED)
				ggml_prec_set_src(n, GGML_PREC_F16, 1);
		}
#endif
	if (!pl->be->iface.graph_optimize) return;
#ifdef SKEIN_GGML_OPTIMIZE_PARAMS
	std::vector<std::pair<ggml_tensor *, ggml_tensor *>> deps;   /* (until, kept) */
	ggml_backend_graph_optimize_params prm = { [](void *u, ggml_tensor *t, ggml_tensor *until) { ((std::vector<std::pair<ggml_tensor *, ggml_tensor *>> *)u)->push_back({ until, t }); }, &deps };
	pl->be->iface.graph_optimize(pl->be, gf, &prm);
	if (deps.empty()) return;
	std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> keep;
	for (auto &d : deps) { auto &k = keep[d.first]; if (std::find(k.begin(), k.end(), d.second) == k.end()) k.push_back(d.second); }
	size_t extra = 0;
	for (auto &k : keep) extra += (k.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
	if ((size_t)gf->n_nodes + extra > (size_t)gf->size) {
		for (auto &d : deps) d.second->flags |= GGML_TENSOR_FLAG_OUTPUT;
		return;
	}
	ggml_init_params ip = { extra * ggml_tensor_overhead(), nullptr, true };
	ggml_context *c = ggml_init(ip);
	pl->dctxs.push_back(c);
	std::unordered_map<const ggml_tensor *, int> pos;
	for (int j = 0; j < gf->n_nodes; j++) pos[gf->nodes[j]] = j;
	std::vector<std::vector<ggml_tensor *>> after((size_t)gf->n_nodes);   /* the views to place after node j: after `until` and what they keep */
	for (int j = 0; j < gf->n_nodes; j++) {   /* (in the graph's order: the same order every time) */
		auto it = keep.find(gf->nodes[j]);
		if (it == keep.end()) continue;
		const std::vector<ggml_tensor *> &kept = it->second;
		for (size_t q = 0; q < kept.size(); q += GGML_MAX_SRC) {
			ggml_tensor *dep = ggml_view_tensor(c, kept[q]);
			pl->keep_views.insert(dep);
			int at = j;
			for (size_t s2 = 0; s2 < GGML_MAX_SRC && q + s2 < kept.size(); s2++) {
				dep->src[s2] = kept[q + s2];
				auto w = pos.find(dep->src[s2]);
				if (w != pos.end()) at = std::max(at, w->second);
			}
			after[(size_t)at].push_back(dep);
		}
	}
	std::vector<ggml_tensor *> order;
	order.reserve((size_t)gf->n_nodes + extra);
	for (int j = 0; j < gf->n_nodes; j++) {
		order.push_back(gf->nodes[j]);
		order.insert(order.end(), after[(size_t)j].begin(), after[(size_t)j].end());
	}
	gf->n_nodes = (int)order.size();
	std::copy(order.begin(), order.end(), gf->nodes);
	recount_uses(pl, gf);
#else
	pl->be->iface.graph_optimize(pl->be, gf);
#endif
}

bool order_for_memory(Plan *pl)
{
	ggml_cgraph *gf = pl->gf;
	if (pl->from) {   /* (compiler round 4) a plan of a count below its bound: the bound's order (the same graph, fewer rows) and the bound's memory,
		 * which holds it: no measure (llama.cpp reserves at the largest batch once and lays every smaller one out in it) */
		pl->order_pick = pl->from->order_pick;
		pl->compute_bytes = pl->from->compute_bytes;
		if (pl->order_pick < 0) return true;
	}
	std::vector<ggml_tensor *> was(gf->nodes, gf->nodes + gf->n_nodes);
	/* (compiler round 4) the nodes without the views that keep a fused kernel's operands (optimize_graph() makes them again for each order). The
	 * orders were made of `was` with them, so none had the graph's node count: on a backend that fuses (ggml-cuda) no other order than the one as
	 * built was ever measured */
	std::vector<ggml_tensor *> nodes0;
	for (ggml_tensor *t : was) if (!pl->keep_views.count(t)) nodes0.push_back(t);
	auto rebuild = [&](const std::vector<ggml_tensor *> &order) {
		ggml_graph_clear(gf);
		for (ggml_tensor *t : order) ggml_build_forward_expand(gf, t);
		optimize_graph(pl, gf);   /* (as compile() does to the first order) */
		if (pl->own_ops) group_own_ops(gf);
		gen_results_adjacent(pl, gf);
		writes_after_reads(gf, &pl->state_pairs);
		group_together(pl, gf);
	};
	auto real = [](const ggml_tensor *t, int j) { return t->src[j] && t->src[j] != t; };   /* (ggml_cast() names its result as its own second source) */
	std::unordered_map<const ggml_tensor *, int> depth;   /* the longest chain of nodes behind each */
	std::unordered_set<const ggml_tensor *> read;
	for (ggml_tensor *t : was) {
		int d = 0;
		for (int j = 0; j < GGML_MAX_SRC; j++) if (real(t, j)) { auto it = depth.find(t->src[j]); if (it != depth.end()) d = std::max(d, it->second + 1); read.insert(t->src[j]); }
		depth[t] = d;
	}
	std::vector<std::vector<ggml_tensor *>> orders(3);
	for (ggml_tensor *t = ggml_get_first_tensor(pl->gctx); t; t = ggml_get_next_tensor(pl->gctx, t)) if (depth.count(t)) orders[2].push_back(t);
	orders[0] = orders[2];
	std::stable_sort(orders[0].begin(), orders[0].end(), [&](const ggml_tensor *a, const ggml_tensor *b) {
		auto x = pl->made.find(a), y = pl->made.find(b);
		return (x == pl->made.end() ? 0 : x->second) < (y == pl->made.end() ? 0 : y->second);
	});
	std::unordered_set<const ggml_tensor *> done;
	std::vector<std::pair<ggml_tensor *, bool>> st;
	for (ggml_tensor *sink : nodes0) {
		if (read.count(sink)) continue;
		st.push_back({ sink, false });
		while (!st.empty()) {
			auto [t, operands_done] = st.back();
			st.pop_back();
			if (done.count(t)) continue;
			if (operands_done) { done.insert(t); orders[1].push_back(t); continue; }
			st.push_back({ t, true });
			std::vector<ggml_tensor *> ops;
			for (int j = 0; j < GGML_MAX_SRC; j++) if (real(t, j) && depth.count(t->src[j]) && !done.count(t->src[j])) ops.push_back(t->src[j]);
			std::stable_sort(ops.begin(), ops.end(), [&](const ggml_tensor *x, const ggml_tensor *y) { return depth[x] > depth[y]; });
			for (ggml_tensor *o : ops) st.push_back({ o, false });   /* (the last pushed, the shortest chain, is made first) */
		}
	}
	/* (compiler round 4) a fourth order: least peak memory first (PyTorch Inductor's topological_sort_lpmf, torch/_inductor/memory.py at af90e35,
	 * after the paper it cites; the idea, no code). Of the nodes whose operands are made, the one that adds least memory: its own value less the
	 * values it reads last, a node that would raise the peak taken last. Results and the graph's outputs are never freed. The three orders as built
	 * all made Qwen4-35B-A3B's 30 copies of a layer's new state at the graph's end (they are listed after the logits), which kept every layer's
	 * Gated DeltaNet result and convolution input alive to the end: 153 of the 174 MiB of its 64-token plan (2.4 MB a token). (A plan of a
	 * count made from its bound's: only when the bound took it) */
	if (!pl->from || pl->order_pick == 3) {
		auto root = [](const ggml_tensor *t) { while (t->view_src) t = t->view_src; return t; };
		auto own = [](const ggml_tensor *t) { return !t->view_src && !t->data && !t->buffer && !(t->flags & GGML_TENSOR_FLAG_INPUT); };
		const std::vector<ggml_tensor *> &was = nodes0;
		const size_t n = was.size();
		std::unordered_map<const ggml_tensor *, int> idx;
		for (size_t k = 0; k < n; k++) idx[was[k]] = (int)k;
		std::unordered_set<const ggml_tensor *> kept;   /* (results: alive to the end) */
		for (ggml_tensor *t : was) if (t->flags & GGML_TENSOR_FLAG_OUTPUT) kept.insert(root(t));
		for (const OutSpec &o : pl->outs) if (o.t) kept.insert(root(o.t));
		std::vector<std::vector<int>> succ(n);
		std::vector<int> indeg(n, 0);
		std::vector<std::vector<const ggml_tensor *>> reads(n);   /* the values (roots) each node reads */
		std::unordered_map<const ggml_tensor *, int> readers;     /* per value, the nodes left to read it */
		std::unordered_map<const ggml_tensor *, std::vector<int>> read_by;
		std::vector<char> done(n, 0);
		for (size_t k = 0; k < n; k++) {
			ggml_tensor *t = was[k];
			for (int j = 0; j < GGML_MAX_SRC; j++) {
				if (!real(t, j)) continue;
				auto it = idx.find(t->src[j]);
				if (it != idx.end() && std::find(succ[it->second].begin(), succ[it->second].end(), (int)k) == succ[it->second].end()) { succ[it->second].push_back((int)k); indeg[k]++; }
				const ggml_tensor *r = root(t->src[j]);
				if (own(r) && idx.count(r) && std::find(reads[k].begin(), reads[k].end(), r) == reads[k].end()) { reads[k].push_back(r); readers[r]++; read_by[r].push_back((int)k); }
			}
		}
		auto size = [&](size_t k) -> int64_t { return own(was[k]) ? (int64_t)ggml_nbytes(was[k]) : 0; };
		std::vector<int64_t> frees(n, 0);   /* what a node frees if it runs now */
		for (size_t k = 0; k < n; k++) {
			for (const ggml_tensor *r : reads[k]) if (readers[r] == 1 && !kept.count(r)) frees[k] += ggml_nbytes(r);
			if (own(was[k]) && !readers.count(was[k]) && !kept.count(was[k])) frees[k] += size(k);
		}
		std::vector<int> ready;
		for (size_t k = 0; k < n; k++) if (!indeg[k]) ready.push_back((int)k);
		int64_t live = 0, peak = 0;
		std::vector<ggml_tensor *> lp;
		lp.reserve(n);
		while (!ready.empty()) {
			size_t pick = 0;
			std::tuple<int64_t, int64_t, int> best{ INT64_MAX, INT64_MAX, INT32_MAX };
			for (size_t q = 0; q < ready.size(); q++) {
				const int k = ready[q];
				const int64_t sz = size(k);
				std::tuple<int64_t, int64_t, int> key{ live + sz > peak ? sz : 0, sz - frees[k], k };
				if (key < best) { best = key; pick = q; }
			}
			const int k = ready[pick];
			ready[pick] = ready.back(); ready.pop_back();
			lp.push_back(was[k]);
			live += size(k); peak = std::max(peak, live); live -= frees[k];
			done[k] = 1;
			for (const ggml_tensor *r : reads[k]) {
				if (--readers[r] != 1 || kept.count(r)) continue;
				for (int y : read_by[r]) if (!done[y]) frees[y] += ggml_nbytes(r);   /* (the one left to read it frees it) */
			}
			for (int y : succ[k]) if (!--indeg[y]) ready.push_back(y);
		}
		if (lp.size() == n) orders.push_back(lp);
	}
	/* (compiler round 4) each order keeps the runs of the order as built that the backend fuses as neighbours: a run of up to 8 nodes whose every
	 * node but the last is read only inside the run (an RMS norm and its product; the gate's and the up's products and their GLU; ggml-cuda's
	 * fusions, ggml_cuda_can_fuse(), are of neighbours; a generated kernel's node is in none, ggml does not fuse it). The run is put where its last node is in the order: its other nodes are its last's
	 * ancestors, so the order stays one its operands come first in. An order made without them lost those fusions: Qwen4-35B-A3B's decode step,
	 * in the order from its outputs back (2 MiB less), computed in 10.36 ms where the order as built took 10.25 */
	{
		const size_t n = nodes0.size();
		std::unordered_map<const ggml_tensor *, int> at;
		for (size_t k = 0; k < n; k++) at[nodes0[k]] = (int)k;
		std::vector<std::vector<int>> rd(n);   /* each node's readers, by their index as built */
		for (size_t k = 0; k < n; k++) for (int j = 0; j < GGML_MAX_SRC; j++) {
			if (!real(nodes0[k], j)) continue;
			auto it = at.find(nodes0[k]->src[j]);
			if (it != at.end() && std::find(rd[it->second].begin(), rd[it->second].end(), (int)k) == rd[it->second].end()) rd[it->second].push_back((int)k);
		}
		std::vector<int> run_end(n, -1);   /* per node that starts a run, its last node */
		for (size_t k = 0; k < n;) {
			int last = -1;
			auto apart = [&](const ggml_tensor *t) { return own_op(t); };
			for (size_t m = k + 1; m < n && m < k + 8 && !apart(nodes0[k]); m++) {
				if (apart(nodes0[m])) break;   /* (a generated kernel's node: ggml fuses none) */
				bool ok = true;
				for (size_t q = k; q < m && ok; q++) {
					ok = !rd[q].empty() && !(nodes0[q]->flags & GGML_TENSOR_FLAG_OUTPUT);
					for (int r : rd[q]) if (r > (int)m) ok = false;
				}
				if (ok) last = (int)m;
			}
			if (last < 0) { k++; continue; }
			run_end[k] = last;
			k = (size_t)last + 1;
		}
		std::vector<int> in_run(n, -1);   /* per node, the first of its run */
		for (size_t k = 0; k < n; k++) if (run_end[k] >= 0) for (int q = (int)k; q <= run_end[k]; q++) in_run[q] = (int)k;
		for (std::vector<ggml_tensor *> &o : orders) {
			if (o.size() != n) continue;
			std::vector<ggml_tensor *> r;
			r.reserve(n);
			for (ggml_tensor *t : o) {
				auto it = at.find(t);
				if (it == at.end()) { r.push_back(t); continue; }
				const int k = it->second, h = in_run[k];
				if (h < 0) r.push_back(t);
				else if (run_end[h] == k) for (int q = h; q <= k; q++) r.push_back(nodes0[q]);   /* (its last: the run) */
			}
			o.swap(r);
		}
	}
	/* (ternary round 12, issue #7) the order chosen for a graph of the same operations (another length of a prompt's run, another row count) is
	 * taken again without measuring the others: four measures and three rebuilds were 0.8 s of the 1.0 s a new prompt length of the 27B took
	 * to compile. Keyed by the device, the nodes' operations and types in their order as built, and the size class of the largest value (its
	 * elements' power of two: a prompt's runs of 64 to 127 tokens share one, a decode step of one token has its own) */
	if (pl->from) {   /* (the bound's order, taken without a measure) */
		if (pl->order_pick < (int)orders.size() && orders[pl->order_pick].size() == nodes0.size()) rebuild(orders[pl->order_pick]);
		else pl->order_pick = -1;
		recount_uses(pl, gf);
		return true;
	}
	uint64_t shape = 1469598103934665603ull ^ (uint64_t)pl->dev;
	int64_t largest = 1;
	for (ggml_tensor *t : was) { shape = (shape ^ ((uint64_t)t->op << 8 | (uint64_t)t->type)) * 1099511628211ull; largest = std::max<int64_t>(largest, ggml_nelements(t)); }
	int size_class = 0;
	while ((int64_t(1) << size_class) < largest) size_class++;
	shape = (shape ^ (uint64_t)size_class) * 1099511628211ull;
	static std::mutex picks_mu;
	static std::unordered_map<uint64_t, int> picks;   /* the order taken: -1 as built, else its index */
	int known = -2;
	{ std::lock_guard<std::mutex> lk(picks_mu); auto it = picks.find(shape); if (it != picks.end()) known = it->second; }
	size_t best = 0;
	bool ok = known <= -1 ? measure_values(pl->alloc->ga, gf, nullptr, nullptr, &best) : false;
	int pick = -1, built = -1;   /* (built: the order the graph is in now) */
	for (size_t k = 0; k < orders.size(); k++) {
		size_t b = 0;
		if (orders[k].size() != nodes0.size() || (known != -2 && known != (int)k)) continue;
		rebuild(orders[k]);
		built = (int)k;
		int same = 0;   /* (the nodes but the views that keep a fusion's operands: an order may fuse otherwise, and keep other operands) */
		for (int j = 0; j < gf->n_nodes; j++) same += !pl->keep_views.count(gf->nodes[j]);
		bool m = same == (int)nodes0.size() && measure_values(pl->alloc->ga, gf, nullptr, nullptr, &b);
		if (getenv("SKEIN_GGML_MEMDUMP")) fprintf(stderr, "[memdump] order %zu: %s %.1f MiB (as built: %.1f MiB)\n", k, m ? "measured" : "failed", b / 1048576.0, best / 1048576.0);
		if (m && (!ok || b < best)) { best = b; ok = true; pick = (int)k; }
	}
	/* (compiler round 2: the plan does not depend on process history) the graph as built, again: its nodes in their order, and the empty views
	 * the backend's graph_optimize asked for (optimize_graph() made them as nodes of no operation: expanded again from `was` they are leaves
	 * and gone). A first compile that picked the order as built restored it so, a later one, taking the remembered pick, kept the graph as it
	 * was: two nodes more a layer, another plan_info and fingerprint for the same graph (tests/ggml/plan_same_twice.phpt) */
	auto as_built = [&]() {
		std::vector<ggml_tensor *> base;
		for (ggml_tensor *t : was) if (!pl->keep_views.count(t)) base.push_back(t);
		rebuild(base);
	};
	if (known >= 0 && !ok) {   /* (the order taken before did not measure here: the graph as built) */
		as_built();
		ok = measure_values(pl->alloc->ga, gf, nullptr, nullptr, &best);
		pick = built = -1;
		known = -2;
	}
	if (ok && known == -2) { std::lock_guard<std::mutex> lk(picks_mu); picks[shape] = pick; }
	pl->order_pick = pick;
	if (pick != built) {
		if (pick < 0) as_built();
		else rebuild(orders[pick]);
	}
	recount_uses(pl, gf);
	pl->compute_bytes = best;
	if (getenv("SKEIN_GGML_MEMDUMP")) {   /* (compiler round 4) the values alive at the graph's peak, in its order, each freed after its last reader (ggml's
	                                        * allocator's rule, without its holes): what holds the plan's memory, grouped by operation, type and shape */
		/* (compiler 4) not a result declared to be computed in an input's memory (option in_place: AdamW's p, m and v, a copy of the input
		 * computed as nothing there): the graph does not hold it ("laid out in ..., ... with them as values"). Listed as a result's memory, it
		 * read as a copy the step made of every parameter and moment */
		std::unordered_set<const ggml_tensor *> nothing;
		for (const Plan::StatePair &sp : pl->state_pairs) if (sp.copy) nothing.insert(sp.out);
		for (const auto &db : pl->declared_bound) nothing.insert(db.first);
		for (const auto &d : pl->declared) if (d.first >= 0 && (size_t)d.first < pl->outs.size() && pl->outs[d.first].t) {   /* (asked before declare_pairs(): the option's pairs) */
			ggml_tensor *o = pl->outs[d.first].t, *b = copy_root(o);
			nothing.insert(o->view_src ? o->view_src : o);
			if (b) nothing.insert(b);
		}
		auto own = [&](const ggml_tensor *t) { return t && !t->view_src && !t->data && !t->buffer && !(t->flags & GGML_TENSOR_FLAG_INPUT) && !nothing.count(t); };
		const int n = ggml_graph_n_nodes(gf);
		std::unordered_map<const ggml_tensor *, int> last;
		for (int k = 0; k < n; k++) { ggml_tensor *t = ggml_graph_node(gf, k); for (int j = 0; j < GGML_MAX_SRC; j++) if (ggml_tensor *s = t->src[j]) last[s->view_src ? s->view_src : s] = k; }
		std::unordered_set<const ggml_tensor *> outs;   /* (the memory of a result: kept to the end) */
		for (int k = 0; k < n; k++) { ggml_tensor *t = ggml_graph_node(gf, k); if (t->flags & GGML_TENSOR_FLAG_OUTPUT) outs.insert(t->view_src ? t->view_src : t); }
		for (const OutSpec &o : pl->outs) if (o.t) outs.insert(o.t->view_src ? o.t->view_src : o.t);
		std::unordered_set<const ggml_tensor *> live;
		size_t now = 0, peak = 0;
		int peak_at = 0;
		std::vector<const ggml_tensor *> at_peak;
		for (int k = 0; k < n; k++) {
			ggml_tensor *t = ggml_graph_node(gf, k);
			if (own(t) && live.insert(t).second) now += ggml_nbytes(t);
			if (now > peak) { peak = now; peak_at = k; at_peak.assign(live.begin(), live.end()); }
			for (int j = 0; j < GGML_MAX_SRC; j++) {
				ggml_tensor *s = t->src[j] ? (t->src[j]->view_src ? t->src[j]->view_src : t->src[j]) : nullptr;
				if (s && last[s] == k && !(s->flags & GGML_TENSOR_FLAG_OUTPUT) && !outs.count(s) && live.erase(s)) now -= ggml_nbytes(s);
			}
		}
		std::map<std::string, std::pair<int, size_t>> by;
		for (const ggml_tensor *t : at_peak) {
			char k[256];
			auto li = last.find(t);
			snprintf(k, sizeof k, "%s %s [%lld,%lld,%lld,%lld]%s%s", ggml_op_desc(t), ggml_type_name(t->type), (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3],
				outs.count(t) ? " (a result's memory)" : "", li != last.end() ? (std::string(" last read by ") + ggml_op_desc(ggml_graph_node(gf, li->second)) + (ggml_graph_node(gf, li->second)->view_src ? " (a view's write)" : "")).c_str() : "");
			by[k].first++; by[k].second += ggml_nbytes(t);
		}
		std::vector<std::pair<size_t, std::string>> v;
		for (auto &e : by) v.push_back({ e.second.second, std::to_string(e.second.first) + " x " + e.first });
		std::sort(v.rbegin(), v.rend());
		fprintf(stderr, "[memdump] the values alive at the peak (node order, freed after the last read): %.1f MiB of the measured %.1f MiB, %zu values, at node %d of %d\n", peak / 1048576.0, best / 1048576.0, at_peak.size(), peak_at, n);
		for (size_t k = 0; k < v.size() && k < 16; k++) fprintf(stderr, "[memdump]   %9.1f MiB %s\n", v[k].first / 1048576.0, v[k].second.c_str());
	}
	return ok;
}
/* while the graph's values are measured, before the weights and inputs have their memory: those marked as having memory of their own (they do
 * by the run). Laid out with the values they were counted as values (a training step's weights and optimizer state: gigabytes), and 3554 of
 * them made more holes than ggml's allocator keeps track of: it aborted the process */

uint64_t plan_need(const Plan *pl);
static uint64_t vis_scratch(const Plan *pl);
static uint64_t plan_values(const Plan *pl);
sk_status oom(const Plan *pl, const char *what, uint64_t more);
sk_status oom_temps(const Plan *pl, uint64_t more, uint64_t free);

/* (ternary round 12, issue #7) What a graph's operations take on ggml-cuda besides its values, at most: memory taken during a run and kept.
 * Two kinds that are held together: the plugin's own scratch buffers (a Q5_0 copy of an AWQ weight for MMQ, staging; each grown to the largest
 * asked, by half again, never given back) and ggml-cuda's pool (an operand converted to Float16 or Q8_1, a Float16 result staged for cuBLAS,
 * flash attention's partial sums; it grows to the largest one operation asked and keeps it). So: the largest weight copy of a product of more
 * than 16 rows (0.75 bytes per weight element, times 1.5 for the growth), plus the largest operation's operands and result (2 bytes per element
 * of its result and of each operand that is not a weight; flash attention 16 per element of its result and 2 per element of its keys and values).
 * Measured on the 27B AWQ (runs/ternary/r16/mem2.out): passes of 512, 1024, 2048, 4096 tokens took 218, 254, 324, 460 MiB besides their values;
 * this bound with 128 MiB more gave 280, 330, 430, 630. A pass of 5325 tokens was let run on its values' measure alone and its 994 MiB of values
 * did not fit. (cleanup 3) The 128 MiB that stood for libraries' workspaces and the kernels' fixed scratch is gone: what a device holds of those
 * is measured (Dev::temps, Dev::fixed). The bound is a plan's temporaries before it has run, and where nothing can be measured */
uint64_t temp_bound(const Plan *pl, uint64_t *fixed = nullptr)
{
	ggml_cgraph *gf = pl->gf;
	double copy = 0, act = 0;
	const int n = ggml_graph_n_nodes(gf);
	auto weight = [](const ggml_tensor *s) { return s->op == GGML_OP_NONE && (ggml_is_quantized(s->type) || s->type == GGML_TYPE_I8 || s->type == GGML_TYPE_F16 || s->type == GGML_TYPE_BF16); };
	/* the plugin's vision.cu operations and the generated kernels take nothing of the device's pools: their scratch is the plan's own memory
	 * (vis_scratch(), counted apart), their results the graph's. Counted as products (2 bytes an element of their operands and result), the
	 * largest of a training step's (the chess encoder's gelu_grad, its attention_grad) was a bound that grew with the batch: 1.16 GB of
	 * temporaries refused the step at batch 3072, where nothing of it is taken */
	std::unordered_set<const void *> vis;
	for (const VisOp &x : pl->vis_ops) vis.insert(&x);
	for (int k = 0; k < n; k++) {
		const ggml_tensor *t = ggml_graph_node(gf, k);
		double a = 0;
		const AdOp *ad = nullptr;
		if (own_op(t) && (vis.count(custom_params(t).userdata) || pl->gen_nodes.count(t) || custom_params(t).userdata == (const void *)&gen_holder_own)) continue;
		if (own_op(t)) for (const AdOp &x : pl->ad_ops) if ((const void *)&x == custom_params(t).userdata) ad = &x;
		if (ad) {
			/* the plugin's decode attention (attn_decode.cu): it reads each row's keys and values in its slot of the pools where they are, and its
			 * temporaries are its result and its split parts (B T H splits 4 (D + 2) floats, splits at most one per 128 positions; their buffer
			 * grows by half again, as a weight copy's). Counted as a product's, the whole pools were: 0.8 GB at one row of Qwen3-0.6B with 20
			 * slots of 10,240 positions, a decode refused at load */
			const double splits = (double)((ad->MAX + 127) / 128);
			a = 4.0 * (double)ggml_nelements(t) + 1.5 * (double)t->ne[2] * ad->T * ad->H * splits * 4.0 * (ad->D + 2) * 4.0;
		} else if (t->op == GGML_OP_MUL_MAT && !ggml_is_quantized(t->src[0]->type) && ggml_is_contiguous(t->src[0]) && t->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(t->src[1])) {
			/* (compiler 4) a product of a float first operand, a value or a weight: ggml-cuda converts only the Float32 second operand, and only for a
			 * 16-bit first one (cuBLAS's 16-bit product; a Float16 result staged), never the first. Counted as a weight's product of two computed
			 * values (2 bytes an element of each and of the result), the exact numerics' product of a mixture's gathered experts (BFloat16 copies,
			 * [2048, 512, 1920]) asked 4 GB at 240 tokens of ExpertBlocksTest's model, which the sizing's placement does not count: the flat batch's
			 * compile found no room for them on a 24 GB card */
			const ggml_type w = t->src[0]->type;
			a = w == GGML_TYPE_F32 ? 0.0 : 2.0 * (double)ggml_nelements(t->src[1]) + (w == GGML_TYPE_F16 ? 2.0 * (double)ggml_nelements(t) : 0.0);
		} else if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID || t->op == GGML_OP_OUT_PROD || own_op(t)) {
			a = 2.0 * (double)ggml_nelements(t);
			const ggml_tensor *x = nullptr;
			bool quant = false;
			for (int j = 0; j < GGML_MAX_SRC; j++) {
				const ggml_tensor *s = t->src[j];
				if (!s) continue;
				if (weight(s)) quant = quant || ggml_is_quantized(s->type) || s->type == GGML_TYPE_I8;
				else { a += 2.0 * (double)ggml_nelements(s); if (!x) x = s; }
			}
			const double rows = t->ne[0] > 0 ? (double)ggml_nelements(t) / (double)t->ne[0] : 0;
			if (quant && x && rows > 16) copy = std::max(copy, 0.75 * 1.5 * (double)t->ne[0] * (double)x->ne[0]);
		} else if (t->op == GGML_OP_FLASH_ATTN_EXT) {
			a = 16.0 * (double)ggml_nelements(t);
			for (int j = 1; j <= 2; j++) if (t->src[j] && t->src[j]->type != GGML_TYPE_F16) a += 2.0 * (double)ggml_nelements(t->src[j]);
		}
		act = std::max(act, a);
	}
	if (fixed) *fixed = (uint64_t)copy;   /* (what does not grow with the tokens of a run: a weight's copy; the rest is the operations' operands and results) */
	return (uint64_t)(copy + act);
}

/* (cleanup 3) the temporaries device d holds now: measured (Dev::temps) once a run was, else the largest bound of a plan let compile there */
uint64_t dev_temps(int d) { return devs[d].temps != UINT64_MAX ? devs[d].temps : devs[d].temp_high; }

/* (cleanup 3) the temporaries plan pl's device holds for its runs: what plan_memory_kinds() reports and what compile refuses a plan by. The device's
 * (its plans share the pools: the core counts the largest of a device's plans' figures, once), and for a plan that has not run where it was
 * measured, at least the plan's own bound. UINT64_MAX: not known (a device of no bound: ggml-cpu's work memory, ggml-vulkan's, ggml-metal's) */
uint64_t plan_temps(const Plan *pl)
{
	if (!devs[pl->dev].cuda) return UINT64_MAX;
	const uint64_t d = dev_temps(pl->dev);
	return pl->temps_ran ? d : std::max(d, pl->temp_bytes);
}

/* (cleanup 3) a run's growth of its device's temporaries: proc_used() read before the run's operations are queued (temp_mark()) and after
 * (temp_grew()), its rise added to Dev::temps. Nothing else allocates on the device meanwhile (its lock is held), and what ggml-cuda's pools,
 * cuBLAS and the plugin's own kernels take is taken as they are queued. Read around a plan's runs until three in a row grew nothing (the
 * temporaries of a run are its shapes', and they are the same at every run of a plan; its CUDA graphs are made at its second and third), and
 * around a run that makes a CUDA graph of the whole run */
uint64_t temp_mark(const Plan *pl) { return devs[pl->dev].cuda && pl->temp_quiet < 3 ? proc_used(pl->dev) : UINT64_MAX; }
void temp_grew(Plan *pl, uint64_t before)
{
	const uint64_t after = before == UINT64_MAX ? UINT64_MAX : proc_used(pl->dev);
	if (after == UINT64_MAX) return;
	Dev &d = devs[pl->dev];
	const int64_t g = (int64_t)(after - before);
	const int64_t t = (int64_t)(d.temps == UINT64_MAX ? 0 : d.temps) + g;
	d.temps = t > 0 ? (uint64_t)t : 0;
	pl->temps_ran = true;
	pl->temp_quiet = g > 0 ? 0 : pl->temp_quiet + 1;
}

/* (compiler round 8, decision 45) compile() in two halves. The first makes the plan and lays its graph out without taking any memory on the
 * device: the translation with the plan's options, the backend's reordering, the order taken for memory (compute_bytes). The second gives the
 * weights and the values their memory. A placement asks for the first half of each stage it considers (compile_begin()) and reads what the plan
 * will hold (plan_memory_kinds()), so that the figure it fits a budget with is the compiled plan's own; the stages it keeps are finished
 * (compile_finish()), the others freed. (g_mu and the device's lock held) */
static sk_status compile_front(const sk_program *p, const char *const *options, size_t n, int dev, std::unique_ptr<Plan> &pl, const Plan *from = nullptr)
{
	char why[400] = "";
	pl.reset(new Plan());
	pl->dev = dev;
	pl->from = from;
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "threads=", 8)) pl->threads = atoi(options[i] + 8);
	for (size_t i = 0; i < n; i++) if (!strcmp(options[i], "host_results=true") || !strcmp(options[i], "host_results=1")) pl->host_results = true;
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "in_place=", 9))   /* (compiler round 14) "<output>:<input>,..." of the program: Plan::declared */
		for (const char *c = options[i] + 9; *c;) {
			char *e = nullptr;
			if (*c < '0' || *c > '9') { c++; continue; }
			long o = strtol(c, &e, 10);
			if (*e != ':' || e[1] < '0' || e[1] > '9') { c = e; continue; }
			long q = strtol(e + 1, &e, 10);
			pl->declared.push_back({ (int)o, (int)q });
			c = e;
		}
#ifdef SKEIN_GGML_CUDA_KERNELS
	pl->map_lookups = devs[dev].cuda && !devs[dev].unified;   /* (round 96) the device reads lookup-only tables in host memory (Tr::lookup): those libskein says, sk_program.param_mapped */
#endif
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "pass_delay_us=", 14)) {
		std::string v = options[i] + 14;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		for (size_t a = 0; a < v.size();) {
			size_t c = v.find_first_of(",;", a); if (c == std::string::npos) c = v.size();
			std::string e = v.substr(a, c - a);
			size_t q = e.rfind('=');
			if (q == std::string::npos) return fail(SK_E_VALUE, "ggml: pass_delay_us is <device>=<microseconds>[,...], not '%s'", v.c_str());
			if (e.substr(0, q) == devs[dev].name) { pl->delay_us = atoll(e.c_str() + q + 1); size_t plus = e.find('+', q); pl->delay_row_us = plus == std::string::npos ? 0 : atoll(e.c_str() + plus + 1); }
			a = c + 1;
		}
	}
	/* (compiler 4) option add_delay_us="<device>=<us>[x<count>]": a test hook, a slow reading of the placement's bandwidth probe (an addition of 1M
	 * elements or more alone): each run of such a plan on that device takes <us> longer; with x<count>, the first <count> such plans only */
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "add_delay_us=", 13)) {
		std::string v = options[i] + 13;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		const size_t q = v.rfind('=');
		if (q == std::string::npos) return fail(SK_E_VALUE, "ggml: add_delay_us is <device>=<microseconds>[x<count>], not '%s'", v.c_str());
		bool add = p->nsteps == 3 && p->steps[2].kind == SK_STEP_OP && p->steps[2].op == SKOP_ADD && p->steps[2].ndim == 1 && p->steps[2].dims[0] >= (1 << 20);
		if (add && v.substr(0, q) == devs[dev].name) {
			static std::map<std::string, int64_t> seen;   /* (the plans the hook slowed, per device) */
			const size_t x = v.find('x', q);
			const int64_t count = x == std::string::npos ? -1 : atoll(v.c_str() + x + 1);
			if (count < 0 || seen[devs[dev].name]++ < count) pl->delay_us = atoll(v.c_str() + q + 1);
		}
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "attention_length=", 17)) {
		std::string v = options[i] + 17;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		if (v != "used" && v != "full") return fail(SK_E_VALUE, "ggml: attention_length is used or full, not '%s'", v.c_str());
		pl->attn_len = v == "used";
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "attn_decode=", 12)) {
		std::string v = options[i] + 12;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		pl->attn_decode = !(v == "off" || v == "false" || v == "0");
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "conv_slots=", 11)) {
		std::string v = options[i] + 11;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		pl->conv_slots = !(v == "off" || v == "false" || v == "0");
	}
	for (size_t i = 0; i < n; i++) for (const char *name : { "conv2d_kernel=", "group_norm_kernel=", "upsample_kernel=", "attention_kernel=", "linear_kernel=" }) if (!strncmp(options[i], name, strlen(name))) {
		std::string v = options[i] + strlen(name);
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		(name[0] == 'c' ? pl->vis_conv : name[0] == 'g' ? pl->vis_norm : name[0] == 'a' ? pl->vis_attn : name[0] == 'l' ? pl->vis_linear : pl->vis_up) = !(v == "off" || v == "false" || v == "0");
		if (name[0] == 'c') pl->vis_conv_kind = v == "gemm" ? 1 : v == "implicit" ? 2 : 0;
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "cross_entropy_kernel=", 21)) {
		std::string v = options[i] + 21;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		pl->vis_ce = !(v == "off" || v == "false" || v == "0");
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "batch_norm_kernel=", 18)) {
		std::string v = options[i] + 18;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		pl->vis_bn = !(v == "off" || v == "false" || v == "0");
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "conv2d_grad_kernel=", 19)) {
		std::string v = options[i] + 19;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		pl->vis_conv_grad = !(v == "off" || v == "false" || v == "0");
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "attention_grad_kernel=", 22)) {
		std::string v = options[i] + 22;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		pl->vis_attn_grad = !(v == "off" || v == "false" || v == "0");
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "quant_head=", 11)) {
		std::string v = options[i] + 11;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		pl->quant_head = !(v == "off" || v == "false" || v == "0");
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "quant_head_sigmas=", 18)) {
		std::string v = options[i] + 18;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		char *end = nullptr;
		double r = strtod(v.c_str(), &end);
		if (!end || *end || !(r > 0) || r > 1000) return fail(SK_E_VALUE, "ggml: quant_head_sigmas is a number above 0, not '%s'", v.c_str());
		pl->quant_head_sigmas = (float)r;
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "add_norm=", 9)) {
		std::string v = options[i] + 9;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		pl->add_norm = !(v == "off" || v == "false" || v == "0");
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "q8k_direct=", 11)) {
		std::string v = options[i] + 11;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		pl->q8k_direct = !(v == "off" || v == "false" || v == "0");
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "exact_tanh=", 11)) {
		std::string v = options[i] + 11;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		pl->exact_tanh = !(v == "off" || v == "false" || v == "0");
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "mv16=", 5)) {
		std::string v = options[i] + 5;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		pl->mv16 = !(v == "off" || v == "false" || v == "0");
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "gdn_slots=", 10)) {
		std::string v = options[i] + 10;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		pl->gdn_slots = !(v == "off" || v == "false" || v == "0");
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "q4k_mma=", 8)) {
		std::string v = options[i] + 8;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		pl->q4k_mma = !(v == "off" || v == "false" || v == "0");
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "q4k_mma_sums=", 13)) {
		std::string v = options[i] + 13;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		if (v == "ordered") pl->q4k_ordered = true;
		else if (v == "atomic") pl->q4k_ordered = false;
		else return fail(SK_E_VALUE, "ggml: q4k_mma_sums is ordered or atomic, not '%s'", v.c_str());
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "graph_test=", 11)) pl->graph_test = strtoll(options[i] + 11, nullptr, 10);
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "pool_test=", 10)) pl->pool_test = atoi(options[i] + 10) != 0;
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "temp_test=", 10)) pl->temp_test = strtoll(options[i] + 10, nullptr, 10);
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "graph_budget=", 13)) pl->graph_budget = strtoull(options[i] + 13, nullptr, 10);
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "run_graph=", 10)) {
		std::string v = options[i] + 10;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		pl->run_graph = !(v == "off" || v == "false" || v == "0");
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "awq_kernel=", 11)) {
		std::string v = options[i] + 11;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		pl->awq_kernel = !(v == "off" || v == "false" || v == "0");
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "awq_mmq_from=", 13)) {
		std::string v = options[i] + 13;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		char *end = nullptr;
		long long r = strtoll(v.c_str(), &end, 10);
		if (!end || *end || r < 0) return fail(SK_E_VALUE, "ggml: awq_mmq_from is a row count (0: never), not '%s'", v.c_str());
		pl->awq_mmq_from = r;
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "awq_mv_rows=", 12)) {
		std::string v = options[i] + 12;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		char *end = nullptr;
		long r = strtol(v.c_str(), &end, 10);
		if (!end || *end || r < 0 || r > 4) return fail(SK_E_VALUE, "ggml: awq_mv_rows is 0 to 4, not '%s'", v.c_str());
		pl->awq_mv_rows = (int)r;
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "q2s_rows=", 9)) {
		std::string v = options[i] + 9;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		long long a = 0, b = 0;
		if (sscanf(v.c_str(), "%lld:%lld", &a, &b) == 2 && a >= 1 && b <= 32) { pl->q2s_from = a; pl->q2s_to = b; }
		else if (v == "none" || v == "off") { pl->q2s_from = 1; pl->q2s_to = 0; }
		else return fail(SK_E_VALUE, "ggml: q2s_rows is <from>:<to> (1 to 32) or none, not '%s'", v.c_str());
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "q4k_mma_rows=", 13)) {
		std::string v = options[i] + 13;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		long long a = 0, b = 0;
		if (sscanf(v.c_str(), "%lld:%lld", &a, &b) == 2) { pl->mma_from = a; pl->mma_to = b; }
		else if (v == "none" || v == "off") { pl->mma_from = 1; pl->mma_to = 0; }
		else return fail(SK_E_VALUE, "ggml: q4k_mma_rows is <from>:<to> or none, not '%s'", v.c_str());
	}
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "f16_sums=", 9)) { std::string v = options[i] + 9; if (!v.empty() && v[0] == '"') v = v.substr(1, v.size() > 1 ? v.size() - 2 : 0); pl->f16_sums = v == "on" || v == "true" || v == "1"; }
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "f16_gemm_rows=", 14)) pl->f16_gemm_rows = std::max(0LL, atoll(options[i] + 14 + (options[i][14] == '"')));
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "mmq_from=", 9)) {
		std::string v = options[i] + 9;
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		for (size_t at = 0; at < v.size();) {
			size_t end = v.find(',', at), c = v.find(':', at);
			if (end == std::string::npos) end = v.size();
			if (c < end) for (int t = 0; t < GGML_TYPE_COUNT; t++) if (ggml_type_name((ggml_type)t) && v.compare(at, c - at, ggml_type_name((ggml_type)t)) == 0 && c - at == strlen(ggml_type_name((ggml_type)t))) pl->mmq_from[t] = atoll(v.c_str() + c + 1);
			at = end + 1;
		}
	}
	if (pl->threads <= 0) pl->threads = (int)host_threads();   /* (cleanup round 1: the cores the process may run on; it was half the machine's hardware threads whatever the affinity) */
	if (sk_status st = dev_start(pl->dev)) return st;   /* (compiler 4) a device that did not start: its error, every time it is named */
	pl->be = backend_of(pl->dev);
	if (devs[dev].cuda && !cublas_ready(pl->be)) {   /* (made at device start unless the card was full then: tried again here, an error instead of ggml's abort at the
		                                            * plan's first product) */
		char msg[200];
		snprintf(msg, sizeof msg, "ggml: no memory on %s for cuBLAS's handle and its workspace (4 MiB, 32 on Hopper), which ggml-cuda's products need", devs[dev].name.c_str());
		host->fail_detail(SK_E_OUT_OF_MEMORY, msg, "{\"needs\":4194304}");
		return SK_E_OUT_OF_MEMORY;
	}
	pl->host_mem = ggml_backend_buft_is_host(ggml_backend_get_default_buffer_type(pl->be));
	pl->p = p;
	pl->tc[0] = std::chrono::steady_clock::now();
	if (!translate(pl.get(), p, false, why, sizeof why)) return fail(SK_E_UNSUPPORTED, "ggml: %s", why);
	pl->tc[1] = std::chrono::steady_clock::now();
	/* the backend's own reordering (what ggml_backend_sched does before every compute): it puts independent nodes together, so ggml-vulkan needs
	 * fewer barriers (Llama 3.2 1B: 321 -> 354 tok/s), and keeps the fusions it knows next to each other. Not public API: ggml-backend-impl.h of the
	 * pinned ggml tree; a tree without the member is a compile error here, not a silent loss. The translation also expands some nodes in the order
	 * the fusions want (a rope with its view and set_rows, the experts' weighting after their product, the residual add after their sum) */
	auto to0 = std::chrono::steady_clock::now();
	optimize_graph(pl.get(), pl->gf);
	auto to1 = std::chrono::steady_clock::now();
	if (pl->own_ops) group_own_ops(pl->gf);
	auto to2 = std::chrono::steady_clock::now();
	gen_results_adjacent(pl.get(), pl->gf);
	writes_after_reads(pl->gf, &pl->state_pairs);
	group_together(pl.get(), pl->gf);
	auto to3 = std::chrono::steady_clock::now();
	if (pl->from && getenv("SKEIN_TIMING")) fprintf(stderr, "[timing] ggml: ordering: the backend's %.1f ms, own nodes grouped %.1f ms, writes after reads %.1f ms\n",
		std::chrono::duration<double, std::milli>(to1 - to0).count(), std::chrono::duration<double, std::milli>(to2 - to1).count(), std::chrono::duration<double, std::milli>(to3 - to2).count());


	/* weights the graph does not read are not uploaded: a block-quantised weight replaced by its dequantisation
	 * stayed on the device next to it (the 27B with the plugin's Q4_K product: no memory for the weights) */
	{
		std::set<const ggml_tensor *> read;
		std::vector<const ggml_tensor *> todo;
		for (int k = 0; k < ggml_graph_n_nodes(pl->gf); k++) todo.push_back(ggml_graph_node(pl->gf, k));
		for (int k = 0; k < pl->gf->n_leafs; k++) todo.push_back(pl->gf->leafs[k]);
		for (OutSpec &o : pl->outs) todo.push_back(o.t);
		while (!todo.empty()) {
			const ggml_tensor *t = todo.back();
			todo.pop_back();
			if (!t || !read.insert(t).second) continue;
			for (int j = 0; j < GGML_MAX_SRC; j++) todo.push_back(t->src[j]);
			todo.push_back(t->view_src);
		}
		for (ggml_tensor *t = ggml_get_first_tensor(pl->wctx); t; t = ggml_get_next_tensor(pl->wctx, t)) if (!t->data && !read.count(t)) {
			t->data = lazy_mark;   /* (never read: no memory, nothing uploaded) */
			pl->wkey.erase(t);
		}
		pl->wparams.erase(std::remove_if(pl->wparams.begin(), pl->wparams.end(), [](const std::pair<int32_t, ggml_tensor *> &w) { return w.second->data == lazy_mark; }), pl->wparams.end());
	}
	pl->tc[2] = std::chrono::steady_clock::now();
	{   /* what the graph's values take (ggml's allocator measures it without allocating), before anything is allocated: a plan that does not
		 * fit says how much it needs (plan_memory, and the error's detail) */
		/* (decision 45) measured with an allocator of the plan's own: the device's (compile_back()) holds the layout of the plan that ran last,
		 * which a measure writes over (a plan begun for a placement's fit check and a running plan's next run: its values at another
		 * graph's addresses) */
		pl->alloc = std::make_shared<SharedAlloc>();
		pl->alloc->ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(pl->be));
		BoundMark bm(pl.get());
		if (!order_for_memory(pl.get())) {
			char detail[80];
			snprintf(detail, sizeof detail, "{\"split\":%u}", p->nsteps);
			host->fail_detail(SK_E_BACKEND, "ggml: the program's graph has more values than ggml's memory planner can lay out at once (it keeps track of 256 free "
				"blocks per buffer); placement runs it as several smaller graphs on the same device", detail);
			return SK_E_BACKEND;
		}
	}
	if (!pl->declared.empty()) {   /* (compiler round 14) the results the caller's run computes in its inputs'
		 * memory: the pairs a first run would find, made now (the order above is the one a run keeps: the pairs came after it before too), and the
		 * values measured again without those results. A layout that does not measure so keeps the figure above */
		declare_pairs(pl.get());
		size_t b = 0;
		if (!pl->declared_bound.empty() && !pl->from) {   /* (a plan of a count: the bound's figure) */
			BoundMark bm(pl.get());
			if (measure_values(pl->alloc->ga, pl->gf, nullptr, nullptr, &b)) {
				if (getenv("SKEIN_PLACE_DEBUG") || getenv("SKEIN_GGML_MEMDUMP")) fprintf(stderr, "ggml: %zu results declared to be computed in their inputs' memory: the graph's values laid out in %.1f MiB, %.1f MiB with them as values\n", pl->declared_bound.size(), b / 1048576.0, pl->compute_bytes / 1048576.0);
				pl->compute_bytes = b;
			}
			else pl->declared_bound.clear();
		}
	}
	if (pl->from) { pl->temp_bytes = pl->from->temp_bytes; pl->temp_fixed = pl->from->temp_fixed; }   /* (compiler round 4: the bound's, which hold a smaller count's) */
	else if (devs[pl->dev].cuda) pl->temp_bytes = temp_bound(pl.get(), &pl->temp_fixed);   /* (cleanup 3: a plan begun reports its temporaries too) */
	pl->tc[3] = std::chrono::steady_clock::now();
	return SK_OK;
}

static sk_status compile_back(std::unique_ptr<Plan> &pl)
{
	const sk_program *p = pl->p;
	const int dev = pl->dev;
	{   /* the device's graph memory, shared by its plans */
		std::weak_ptr<SharedAlloc> &wa = shared_allocs[pl->dev];
		pl->alloc = wa.lock();
		if (!pl->alloc) {
			pl->alloc = std::make_shared<SharedAlloc>();
			pl->alloc->ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(pl->be));
			wa = pl->alloc;
		}
	}
	/* weights: the captured tensors and the ones made here, uploaded once */
	std::set<ggml_tensor *> shared;   /* the weights another plan has on the device already: used where they are */
	{   /* those another plan moved off the device come back first (wbuf_restore() takes wcache_mu itself: round 50, it was taken here and the process hung) */
		std::vector<std::shared_ptr<WBuf>> away;
		{
			std::lock_guard<std::mutex> lk(wcache_mu);
			for (auto &kv : pl->wkey) {
				auto it = wcache.find(kv.second);
				if (it == wcache.end()) continue;
				std::shared_ptr<WBuf> h = it->second.owner.lock();
				if (h && h->where && std::find(away.begin(), away.end(), h) == away.end()) away.push_back(h);
			}
		}
		for (auto &h : away) if (h->where && !wbuf_restore(h.get())) return oom(pl.get(), "the weights another plan holds (brought back to the device)");
	}
	if (pl->delay_us == -2) return fail(SK_E_OUT_OF_MEMORY, "ggml: no memory on %s (the test hook pass_delay_us=-2)", devs[dev].name.c_str());   /* (after the shared weights came back) */
	{
		std::lock_guard<std::mutex> lk(wcache_mu);
		for (auto &kv : pl->wkey) {
			auto it = wcache.find(kv.second);
			if (it == wcache.end()) continue;
			std::shared_ptr<WBuf> h = it->second.owner.lock();
			if (!h) { wcache.erase(it); continue; }
			if (h->where) return oom(pl.get(), "the weights another plan holds (brought back to the device)");
			kv.first->data = it->second.data;
			kv.first->buffer = it->second.buffer;
			if (shared.insert(kv.first).second) {
				pl->reads[h->id] += ggml_nbytes(kv.first);
				if (h->in_place || (it->second.ti < h->src.size() && !h->src[it->second.ti].empty())) pl->reads_drop[h->id] += ggml_nbytes(kv.first);   /* (read in place: all of it) */
				if (it->second.ti < h->readers.size()) { h->readers[it->second.ti]++; pl->vouch.push_back({ h.get(), it->second.ti }); }
			}
			if (std::find(pl->held.begin(), pl->held.end(), h) == pl->held.end()) pl->held.push_back(h);
		}
	}
	if (getenv("SKEIN_GGML_TRACE")) {   /* stderr: the weights' bytes by type (those another plan holds already counted apart) */
		std::map<std::string, std::pair<size_t, size_t>> by;
		for (ggml_tensor *t = ggml_get_first_tensor(pl->wctx); t; t = ggml_get_next_tensor(pl->wctx, t)) if (t->data != lazy_mark) (shared.count(t) ? by[ggml_type_name(t->type)].second : by[ggml_type_name(t->type)].first) += ggml_nbytes(t);
		for (auto &kv : by) fprintf(stderr, "weights %-6s %9.1f MiB own %9.1f MiB shared\n", kv.first.c_str(), kv.second.first / 1048576.0, kv.second.second / 1048576.0);
	}
	/* (archs round 8) on a device in host memory (ggml-cpu), a weight uploaded as it is from a captured tensor in host memory (a mapped model file)
	 * is read where it is, as a host input is: no copy next to the mapping. gpt-oss-120b's ggml-cpu stage held its 39.75 GB of weights twice
	 * (the file's pages and an anonymous copy) and the process was killed at its 40 GB limit while the stages were made; gpt-oss-20b with 5.9 GB
	 * on ggml-cpu peaked at 8.3 GB anonymous */
	std::set<ggml_tensor *> in_place_w;
	std::shared_ptr<WBuf> mapped;
	if (pl->host_mem && p->params) {
		const size_t al = ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(pl->be));
		for (auto &wp : pl->wparams) {
			ggml_tensor *w = wp.second;
			const DLManagedTensorVersioned *t = p->params[wp.first];
			if (w->data || w->view_src || shared.count(w) || !t || !rereadable(pl.get(), wp.first) || !p->param_paths || !p->param_paths[wp.first]) continue;   /* (a mapped file's only: a buffer the caller may write to stays a copy) */
			const uint8_t *at = (const uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset;
			const size_t nb = ggml_nbytes(w);
			if ((uintptr_t)at % al) continue;   /* (the bytes the upload below would copy: ggml_nbytes(w) from at) */
			ggml_backend_buffer_t hb = ggml_backend_cpu_buffer_from_ptr((void *)at, nb);
			if (!hb) continue;
			ggml_backend_buffer_set_usage(hb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
			if (!mapped) {
				mapped = std::make_shared<WBuf>();
				mapped->in_place = true;
				mapped->id = wbuf_serial++;
				mapped->dev = pl->dev;
				mapped->owner = pl.get();
			}
			mapped->mbufs.push_back(hb);
			mapped->maps.push_back({ at, nb });
			mapped->tensors.push_back(w);
			mapped->bytes += nb;
			w->data = (void *)at; w->buffer = hb;
			in_place_w.insert(w);
		}
		if (mapped) {   /* (archs round 10) read in when the plan is made (read_ahead()) when they fit what the process may still take: else each
			 * page came in by a major fault on its first use. gpt-oss-20b on ggml-cpu, its experts read where the file has them:
			 * 61,819 major faults, decode steps 0.11 to 1.09 s as the router picked experts not read yet (warm 108-128 ms, llama.cpp 91 ms) */
			uint64_t left = host->struct_size >= offsetof(sk_host_api, host_memory_left) + sizeof host->host_memory_left && host->host_memory_left ? host->host_memory_left() : UINT64_MAX;
			if (left == UINT64_MAX || mapped->bytes <= left) {
				mapped->pf = pl->pf = std::make_shared<Prefetch>();
				pl->pf_maps = mapped->maps;
				pl->prefetch = 1;
			}
			else pl->prefetch = 2;
		}
		if (mapped) {   /* (archs round 9) the plan's weights all the same: a project counts them, and moving them off gives their pages back */
			mapped->droppable = mapped->bytes;
			pl->held.push_back(mapped);
			std::lock_guard<std::mutex> lk(wcache_mu);   /* (a later plan of the same weights reads them here too, under the same id) */
			for (auto &kv : pl->wkey) if (in_place_w.count(kv.first)) wcache[kv.second] = { mapped, kv.first->buffer, kv.first->data };
		}
		if (getenv("SKEIN_GGML_TRACE")) {   /* stderr: the weights read in place, and why the others were not */
			size_t in = 0, out = 0, nofile = 0;
			for (auto &wp : pl->wparams) { size_t nb = ggml_nbytes(wp.second); if (in_place_w.count(wp.second)) in += nb; else { out += nb; if (!p->param_paths || !p->param_paths[wp.first]) nofile += nb; } }
			fprintf(stderr, "weights read in place %.1f MiB, copied %.1f MiB (%.1f MiB of them not from a mapped file)\n", in / 1048576.0, out / 1048576.0, nofile / 1048576.0);
		}
	}
	/* (cleanup 10) a weight that is a captured tensor of this plan's own device, as the plan wants it (the same type and bytes, contiguous, plainly
	 * laid out), is read where it is: no copy of it next to the owner's (a table moved to the card before the model was made was held twice: 296.8 MB
	 * of 593.5 for qwen3-0.6b's embedding, any weight handed in resident was). The plan pins its memory (GT::pins) so that the owner's release
	 * cannot free it under the plan, and a deferred run holds its event on it (ev_r), so that a write waits for the run. Another device's tensor, a
	 * strided one, another layout or type: copied as before (dev_params) */
	if (p->params) {
		for (auto &wp : pl->wparams) {
			ggml_tensor *w = wp.second;
			const DLManagedTensorVersioned *t = p->params[wp.first];
			if (!t || w->data || w->view_src || shared.count(w) || in_place_w.count(w) || t->dl_tensor.byte_offset || !contiguous(t->dl_tensor)) continue;
			GT *g = gt_of(t);
			if (!g || g->dev != pl->dev || g->layout != LAYOUT_PLAIN || g->away || !g->t->data || g->t->type != w->type || ggml_nbytes(g->t) != ggml_nbytes(w) || !ggml_is_contiguous(g->t)) continue;
			w->data = g->t->data; w->buffer = g->t->buffer;
			g->pins++;
			pl->pinned.push_back(g);
			pl->pinned_w.insert(w);
			in_place_w.insert(w);
		}
	}
	std::vector<ggml_tensor *> own_t;   /* the weights this plan places on the device itself */
	for (ggml_tensor *t = ggml_get_first_tensor(pl->wctx); t; t = ggml_get_next_tensor(pl->wctx, t)) if (!t->data && !t->view_src) own_t.push_back(t);
	bool any_own = !own_t.empty();
	/* (archs round 10) a device in host memory: its weights against what the process may still take (its cgroup's cap, libskein's reading), before
	 * they are allocated and written. Allocated past it, the process was killed while it compiled (qwen3-8b Q4_K_M on ggml-cpu, its weights
	 * dequantised to 32 GB under a 40G cap, after 975 s); refused here, a placement plans again with what it needs, a single plan is refused */
	if (any_own && pl->host_mem && host->struct_size >= offsetof(sk_host_api, host_memory_left) + sizeof host->host_memory_left && host->host_memory_left) {
		uint64_t want = 0;
		for (ggml_tensor *t : own_t) want += ggml_nbytes(t);
		uint64_t left = host->host_memory_left();
		if (left != UINT64_MAX && want > left) {
			char what[120];
			snprintf(what, sizeof what, "its weights (%.2f GB; the process may take %.2f GB more)", want / 1e9, left / 1e9);
			return oom(pl.get(), what);
		}
	}
	/* (tp round 1) any device: its weights against what the project's budget there still allows (sk_host_api.device_memory_left), before they are
	 * allocated. A budget was checked only after the compile, which had taken the memory by then: on a GPU shared with other processes the
	 * plan's weights took more than the budget until the run was refused (lw1: 28.6 GB asked for on an L4 under a 6 GB budget) */
	if (any_own && host->struct_size >= offsetof(sk_host_api, device_memory_left) + sizeof host->device_memory_left && host->device_memory_left) {
		uint64_t want = 0;
		for (ggml_tensor *t : own_t) want += ggml_nbytes(t);
		uint64_t left = host->device_memory_left("ggml", devs[pl->dev].name.c_str());
		if (left != UINT64_MAX && want > left) {
			char what[160];
			snprintf(what, sizeof what, "its weights (%.2f GB; the project's budget on %s allows %.2f GB more)", want / 1e9, devs[pl->dev].name.c_str(), left / 1e9);
			return oom(pl.get(), what);
		}
	}
	pl->wbuf = any_own ? ggml_backend_alloc_ctx_tensors(pl->wctx, pl->be) : nullptr;
	if (!pl->wbuf && any_own) {   /* (0.1.0-beta2) weights of no elements only: ggml allocates no buffer for nothing (NULL, which is not out of memory) */
		bool empty = true;
		for (ggml_tensor *t : own_t) empty = empty && ggml_nbytes(t) == 0;
		if (empty && (pl->wbuf = ggml_backend_alloc_buffer(pl->be, ggml_backend_get_alignment(pl->be)))) {
			void *base = ggml_backend_buffer_get_base(pl->wbuf);
			for (ggml_tensor *t : own_t) ggml_backend_tensor_alloc(pl->wbuf, t, base);
		}
	}
	if (!pl->wbuf && any_own) return oom(pl.get(), "the weights");
	if (pl->wbuf) {
		auto own = std::make_shared<WBuf>();
		own->b = pl->wbuf;
		own->id = wbuf_serial++;
		own->bytes = ggml_backend_buffer_get_size(pl->wbuf);
		own->dev = pl->dev;
		own->owner = pl.get();
		own->tensors = own_t;
		own->param_of.assign(own_t.size(), -1);
		own->readers.assign(own_t.size(), 1);
		for (size_t i = 0; i < own_t.size(); i++) pl->vouch.push_back({ own.get(), i });
		{
			std::map<ggml_tensor *, size_t> at;
			for (size_t i = 0; i < own_t.size(); i++) at[own_t[i]] = i;
			for (auto &wp : pl->wparams) { auto it = at.find(wp.second); if (it != at.end()) own->param_of[it->second] = wp.first; }
			for (auto &kv : pl->wkey) { auto it = at.find(kv.first); if (it != at.end() && !shared.count(kv.first)) own->wkeys.push_back({ kv.second, it->second }); }
		}
		own->src.assign(own_t.size(), {});
		for (size_t i = 0; i < own_t.size(); i++) {
			auto jt = pl->wjoined.find(own_t[i]);
			std::vector<int32_t> from = jt != pl->wjoined.end() ? jt->second : std::vector<int32_t>{ own->param_of[i] };
			bool ok = true;
			for (int32_t q : from) ok = ok && rereadable(pl.get(), q);
			if (!ok) continue;
			for (int32_t q : from) {
				const DLManagedTensorVersioned *t = p->params[q];
				size_t nb = from.size() == 1 ? ggml_nbytes(own_t[i]) : (size_t)numel(t->dl_tensor) * t->dl_tensor.dtype.bits / 8;   /* (a joined one's: Float32/16 weights) */
				own->src[i].push_back({ (const uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset, nb });
			}
			own->droppable += ggml_nbytes(own_t[i]);
		}
		pl->held.push_back(own);
		std::lock_guard<std::mutex> lk(wcache_mu);
		for (auto &kv : pl->wkey) if (!shared.count(kv.first) && !in_place_w.count(kv.first)) { wcache[kv.second] = { own, kv.first->buffer, kv.first->data }; }   /* (one read in place: each plan maps it itself) */
		for (auto &k : own->wkeys) wcache[k.first].ti = k.second;
	}
	for (auto &h : pl->held) h->users.insert(pl.get());
	Upload up(pl->dev);   /* (widen round 4) through pinned staging memory where the device has it */
	for (auto &wp : pl->wparams) {
		const DLManagedTensorVersioned *t = p->params ? p->params[wp.first] : nullptr;
		GT *gt = t ? gt_of(t) : nullptr;
		if (gt && !in_place_w.count(wp.second) && (gt->dev == pl->dev || (gt->layout == LAYOUT_PLAIN && gt->t->type == wp.second->type && ggml_nbytes(gt->t) == ggml_nbytes(wp.second) && contiguous(t->dl_tensor))))
			pl->dev_params.push_back({ gt, wp.second, gt->wver });   /* (a shared one too: this plan may run without its owner; another device's: through the host) */
		if (shared.count(wp.second) || in_place_w.count(wp.second)) continue;
		if (!t) return fail(SK_E_INVALID_ARGUMENT, "ggml: the plan needs the captured tensors (SK_BACKEND_CONST_PARAMS)");
		if (gt && gt->dev == pl->dev) { ggml_backend_tensor_copy(gt->t, wp.second); continue; }
		if (t->dl_tensor.device.device_type != kDLCPU || !contiguous(t->dl_tensor)) {   /* (another device's tensor, or a strided view: packed through the host) */
			std::vector<uint8_t> b;
			if (!host_bytes(t, b) || b.size() != ggml_nbytes(wp.second)) return fail(SK_E_UNSUPPORTED, "ggml: a weight in memory it cannot read");
			up.put(wp.second, b.data(), 0, b.size());
			continue;
		}
		up.put(wp.second, (const uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset, 0, ggml_nbytes(wp.second));
	}
	{   /* the weights made on the host: each made while the one before is copied (widen round 4: on a worker thread, one ahead, so the host holds
		 * two at most; before, made and then written one at a time) */
		std::vector<std::pair<ggml_tensor *, size_t>> fills;
		for (ggml_tensor *t = ggml_get_first_tensor(pl->wctx); t; t = ggml_get_next_tensor(pl->wctx, t)) {
			const char *nm = ggml_get_name(t);
			if (nm[0] != 'w') continue;
			size_t k = (size_t)atoi(nm + 1);
			if (k >= pl->wdata.size()) continue;
			if (pl->wdata[k].second && !shared.count(t) && t->data != lazy_mark) fills.push_back({ t, k });
			else pl->wdata[k].second = nullptr;
		}
		auto make = [pl = pl.get()](ggml_tensor *t, size_t k) { HostBytes hb(ggml_nbytes(t)); pl->wdata[k].second(hb.data()); pl->wdata[k].second = nullptr; return hb; };
		std::future<HostBytes> ahead;
		if (!fills.empty()) ahead = std::async(std::launch::async, make, fills[0].first, fills[0].second);
		for (size_t i = 0; i < fills.size(); i++) {
			HostBytes hb = ahead.get();
			if (i + 1 < fills.size()) ahead = std::async(std::launch::async, make, fills[i + 1].first, fills[i + 1].second);
			up.put(fills[i].first, hb.data(), 0, hb.size());   /* (staged before put() returns: hb can go) */
		}
	}
	up.finish();
	if (getenv("SKEIN_TIMING")) up.report();
	/* (round 104) what this plan wrote to the device and what it shares with the graph's other plans (plan_info: weights_uploaded, weights_shared) */
	pl->w_uploaded = pl->wbuf ? ggml_backend_buffer_get_size(pl->wbuf) : 0;
	pl->w_shared = 0;
	for (ggml_tensor *t : shared) pl->w_shared += ggml_nbytes(t);
	if (getenv("SKEIN_TIMING")) {
		auto D = [](std::chrono::steady_clock::time_point x, std::chrono::steady_clock::time_point y) { return std::chrono::duration<double>(y - x).count(); };
		fprintf(stderr, "[timing] ggml: translation (the host-made weights included) %.2f s, ordering %.2f s, the memory plan %.2f s, weights to the device %.2f s (%.1f MiB written, %.1f MiB shared with other plans)\n",
			D(pl->tc[0], pl->tc[1]), D(pl->tc[1], pl->tc[2]), D(pl->tc[2], pl->tc[3]), D(pl->tc[3], std::chrono::steady_clock::now()), pl->w_uploaded / 1048576.0, pl->w_shared / 1048576.0);
	}
	pl->ibuf = ggml_backend_alloc_ctx_tensors(pl->ictx, pl->be);
	if (!pl->ibuf && ggml_backend_alloc_ctx_tensors_from_buft_size(pl->ictx, ggml_backend_get_default_buffer_type(pl->be)) > 0) return oom(pl.get(), "its inputs");   /* (NULL too where every one has no elements) */
	for (ggml_tensor *t = ggml_get_first_tensor(pl->lctx); t; t = ggml_get_next_tensor(pl->lctx, t)) t->data = lazy_mark;   /* (the graph's memory does not hold them) */
	pl->alloc->last = nullptr;   /* (reserve() lays out this graph: the plan that held the memory allocates again) */
	{
		BoundMark bm(pl.get());
		if (!ggml_gallocr_reserve(pl->alloc->ga, pl->gf)) return oom(pl.get(), "the graph's values");
	}
	if (devs[dev].cuda) {   /* (ternary round 12) its temporaries: refused here, before a run, if the device has not the memory the pools would grow by */
		/* (cleanup 3: the growth of the bound over the largest let compile; what the device holds is reported by plan_temps()) against what is
		 * free there, within the project's budget (sk_host_api.device_memory_left; cleanup 4: the budget too). The refusal says what the plan needs
		 * with that growth, so the placement plans again with it */
		const uint64_t need = pl->temp_bytes > devs[dev].temp_high ? pl->temp_bytes - devs[dev].temp_high : 0;
		if (need) {   /* (only then: most plans grow no temporaries) */
			uint64_t fr = dev_free(dev);
			if (host->struct_size >= offsetof(sk_host_api, device_memory_left) + sizeof host->device_memory_left && host->device_memory_left) fr = std::min(fr, host->device_memory_left("ggml", devs[dev].name.c_str()));
			if (pl->temp_test > 0) fr = std::min<uint64_t>(fr, (uint64_t)pl->temp_test);
			if (fr < need) return oom_temps(pl.get(), need, fr);
		}
		devs[dev].temp_high = std::max(devs[dev].temp_high, pl->temp_bytes);
	}
	if (getenv("SKEIN_GGML_MEMDUMP")) {   /* (debug) the graph's values alive at the peak of a walk in node order (views: their source's) */
		ggml_cgraph *gf = pl->gf;
		int nn = ggml_graph_n_nodes(gf);
		std::unordered_map<ggml_tensor *, int> born, last;
		auto root = [](ggml_tensor *t) { while (t->view_src) t = t->view_src; return t; };
		for (int k = 0; k < nn; k++) {
			ggml_tensor *t = ggml_graph_node(gf, k), *r = root(t);
			if (r == t && !born.count(t)) born[t] = k;
			last[r] = std::max(last[r], k);
			for (int j = 0; j < GGML_MAX_SRC; j++) if (t->src[j]) { ggml_tensor *q = root(t->src[j]); if (born.count(q)) last[q] = std::max(last[q], k); }
		}
		size_t cur = 0, peak = 0; int at = 0;
		std::vector<std::vector<ggml_tensor *>> dies(nn);
		for (auto &kv : last) if (born.count(kv.first) && !(kv.first->flags & GGML_TENSOR_FLAG_OUTPUT)) dies[kv.second].push_back(kv.first);
		for (int k = 0; k < nn; k++) {
			ggml_tensor *t = ggml_graph_node(gf, k);
			if (born.count(t) && born[t] == k) cur += ggml_nbytes(t);
			if (cur > peak) { peak = cur; at = k; }
			for (ggml_tensor *d : dies[k]) cur -= ggml_nbytes(d);
		}
		if (!strcmp(getenv("SKEIN_GGML_MEMDUMP"), "nodes")) {   /* every value the graph's memory holds, in bytes (small graphs: alignment, scratch) */
			ggml_backend_buffer_type_t bt = ggml_backend_get_default_buffer_type(pl->be);
			const size_t al = ggml_backend_buft_get_alignment(bt);
			size_t sn = 0, sa = 0; int cnt = 0;
			for (int k = 0; k < nn; k++) {
				ggml_tensor *t = ggml_graph_node(gf, k);
				if (t->view_src || !born.count(t) || born[t] != k) continue;
				sn += ggml_nbytes(t); sa += padded_size(bt, t); cnt++;
				fprintf(stderr, "[memdump]   node %4d %-14s %-5s [%lld %lld %lld %lld] %zu bytes (%zu aligned) %s\n", k, ggml_op_desc(t), ggml_type_name(t->type), (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3],
					ggml_nbytes(t), (size_t)padded_size(bt, t), t->name);
			}
			fprintf(stderr, "[memdump] %d values made, %zu bytes, %zu aligned to %zu; gallocr %zu bytes\n", cnt, sn, sa, al, ggml_gallocr_get_buffer_size(pl->alloc->ga, 0));
			auto asz = [&](ggml_tensor *t) { return (size_t)padded_size(bt, t); };
			size_t c2 = 0, p2 = 0; int at2 = 0, n2 = 0, np2 = 0;
			for (int k = 0; k < nn; k++) {
				ggml_tensor *t = ggml_graph_node(gf, k);
				if (born.count(t) && born[t] == k) { c2 += asz(t); n2++; }
				if (c2 > p2) { p2 = c2; at2 = k; np2 = n2; }
				for (ggml_tensor *d : dies[k]) { c2 -= asz(d); n2--; }
			}
			fprintf(stderr, "[memdump] aligned walk peak %zu bytes at node %d, %d values alive:\n", p2, at2, np2);
			for (auto &kv : born) if (kv.second <= at2 && (last[kv.first] >= at2 || (kv.first->flags & GGML_TENSOR_FLAG_OUTPUT)))
				fprintf(stderr, "[memdump]   alive %5d..%5d %-10s %zu bytes %s\n", kv.second, last[kv.first], ggml_op_desc(kv.first), asz(kv.first), kv.first->name);
		}
		fprintf(stderr, "[memdump] %d nodes, gallocr %.1f MiB, walk peak %.1f MiB at node %d; alive there (>= 8 MiB):\n", nn, ggml_gallocr_get_buffer_size(pl->alloc->ga, 0) / 1048576.0, peak / 1048576.0, at);
		for (auto &kv : born) if (kv.second <= at && (last[kv.first] >= at || (kv.first->flags & GGML_TENSOR_FLAG_OUTPUT)) && ggml_nbytes(kv.first) >= ((size_t)(getenv("SKEIN_GGML_MEMDUMP_MIN") ? atoi(getenv("SKEIN_GGML_MEMDUMP_MIN")) : 8) << 20))
			fprintf(stderr, "[memdump]   %8.1f MiB node %5d..%5d %-14s %-5s [%lld %lld %lld %lld] %s%s <- %s %s\n", ggml_nbytes(kv.first) / 1048576.0, kv.second, last[kv.first], ggml_op_desc(kv.first), ggml_type_name(kv.first->type),
				(long long)kv.first->ne[0], (long long)kv.first->ne[1], (long long)kv.first->ne[2], (long long)kv.first->ne[3], kv.first->name, (kv.first->flags & GGML_TENSOR_FLAG_OUTPUT) ? " (output)" : "",
				kv.first->src[0] ? ggml_op_desc(kv.first->src[0]) : "-", kv.first->src[1] ? ggml_op_desc(kv.first->src[1]) : "-");
	}
	return SK_OK;
}

/* (compiler round 4) what a plan made for a bound keeps to make the plans of other counts (Plan::Bounded) */
static void keep_bounded(Plan *pl, const sk_program *p, const char *const *options, size_t n)
{
	if (!p->ndim_classes) return;
	pl->bounded.reset(new Plan::Bounded());
	for (size_t i = 0; i < n; i++) pl->bounded->opts.push_back(options[i]);
	if (p->params) pl->bounded->params.assign(p->params, p->params + p->nparams);
	if (p->param_paths) pl->bounded->paths.assign(p->param_paths, p->param_paths + p->nparams);
	if (p->param_offsets) pl->bounded->offs.assign(p->param_offsets, p->param_offsets + p->nparams);
}

/* (compiler round 4) the plan of a run's token count: pl itself at the bound, else the plan made for that count (made now the first time) */
static sk_status instance(Plan *pl, const DLManagedTensorVersioned *const *inputs, Plan **out)
{
	*out = pl;
	if (!pl->bounded) return SK_OK;
	int64_t n = -1;
	if (sk_status st = sk_program_count(pl->p, inputs, &n); st != SK_OK) return fail(st, "ggml: %s", sk_last_error() && sk_last_error()->message ? sk_last_error()->message : "a run of no count of its plan's");
	if (n == pl->p->n_hi) return SK_OK;
	Plan::Bounded &b = *pl->bounded;
	auto it = b.at.find(n);
	if (it != b.at.end()) { *out = it->second.get(); return SK_OK; }
	auto t0 = std::chrono::steady_clock::now();
	sk_sized_program *sz = nullptr;
	if (sk_status st = sk_program_sized(pl->p, inputs, nullptr, &sz); st != SK_OK) return fail(st, "ggml: %s", sk_last_error() && sk_last_error()->message ? sk_last_error()->message : "the plan's program at a run's count");
	b.sized[n] = sz;
	sz->p.params = b.params.empty() ? nullptr : b.params.data();
	sz->p.param_paths = b.paths.empty() ? nullptr : b.paths.data();
	sz->p.param_offsets = b.offs.empty() ? nullptr : b.offs.data();
	std::vector<const char *> o;
	for (const std::string &s : b.opts) o.push_back(s.c_str());
	std::unique_ptr<Plan> ip;
	sk_status st = compile_front(&sz->p, o.data(), o.size(), pl->dev, ip, pl);
	if (st == SK_OK) st = compile_back(ip);
	if (st != SK_OK) return st;
	sz->p.params = nullptr; sz->p.param_paths = nullptr; sz->p.param_offsets = nullptr;
	b.made_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
	if (getenv("SKEIN_TIMING")) {
		auto D = [](std::chrono::steady_clock::time_point x, std::chrono::steady_clock::time_point y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
		fprintf(stderr, "[timing] ggml: the plan of %lld tokens made from the bound's (%lld) in %.1f ms (sized %.1f, translated %.1f, ordered %.1f, laid out %.1f, the rest %.1f)\n", (long long)n, (long long)pl->p->n_hi, D(t0, std::chrono::steady_clock::now()),
			D(t0, ip->tc[0]), D(ip->tc[0], ip->tc[1]), D(ip->tc[1], ip->tc[2]), D(ip->tc[2], ip->tc[3]), D(ip->tc[3], std::chrono::steady_clock::now()));
	}
	*out = (b.at[n] = std::move(ip)).get();
	return SK_OK;
}

sk_status g_compile(void *, const sk_program *p, const char *const *options, size_t n, void **plan_out)
{
	char why[400] = "";
	int dev = option_device(options, n);
	if (dev == -2) return SK_E_DEVICE;
	if (dev < 0) { std::lock_guard<std::recursive_mutex> lk(g_mu); dev = device_for(p, why, sizeof why); }   /* no device option: the first preferred device that runs it */
	if (dev < 0) return fail(SK_E_DEVICE, "ggml: no device");
	DevLock dl(dev);
	std::lock_guard<std::recursive_mutex> lk(g_mu);
	std::unique_ptr<Plan> pl;
	if (sk_status r = compile_front(p, options, n, dev, pl)) return r;
	if (sk_status r = compile_back(pl)) return r;
	keep_bounded(pl.get(), p, options, n);
	*plan_out = pl.release();
	return SK_OK;
}

/* sk_backend.compile_begin, compile_finish (decision 45): see compile_front() */
sk_status g_compile_begin(void *, const sk_program *p, const char *const *options, size_t n, void **plan_out)
{
	char why[400] = "";
	int dev = option_device(options, n);
	if (dev == -2) return SK_E_DEVICE;
	if (dev < 0) { std::lock_guard<std::recursive_mutex> lk(g_mu); dev = device_for(p, why, sizeof why); }   /* no device option: the first preferred device that runs it */
	if (dev < 0) return fail(SK_E_DEVICE, "ggml: no device");
	DevLock dl(dev);
	std::lock_guard<std::recursive_mutex> lk(g_mu);
	std::unique_ptr<Plan> pl;
	if (sk_status r = compile_front(p, options, n, dev, pl)) return r;
	keep_bounded(pl.get(), p, options, n);
	pl->begun = true;
	*plan_out = pl.release();
	return SK_OK;
}

sk_status g_compile_finish(void *, void *plan)
{
	Plan *raw = (Plan *)plan;
	if (!raw->begun) return SK_OK;
	DevLock dl(raw->dev);
	std::lock_guard<std::recursive_mutex> lk(g_mu);
	std::unique_ptr<Plan> pl(raw);
	sk_status r = compile_back(pl);
	pl.release();   /* (the caller's, finished or not: free_plan()) */
	if (r == SK_OK) raw->begun = false;
	return r;
}

/* stats()' "backend_info" of a plan: its graph's nodes, the nodes the plugin runs itself (own_op) and the parts ggml computes between them */
void g_plan_info(void *, void *plan, char *buf, size_t n)
{
	Plan *pl = (Plan *)plan;
	DevLock dl(pl->dev);
	std::lock_guard<std::recursive_mutex> lk(g_mu);
	int nodes = pl->gf ? ggml_graph_n_nodes(pl->gf) : 0, own = 0, parts = 0, concats = 0, view_copies = 0, computing = 0, elementwise = 0;
	bool in = false;   /* (parts as compute_own_ops gives them to ggml: those with a node that computes) */
	std::set<const ggml_tensor *> made_nothing;   /* (compiler 4) copies of an input computed in its memory (a state's in place): a run makes them nothing */
	for (const Plan::StatePair &sp : pl->state_pairs) if (sp.ok && sp.copy) made_nothing.insert(sp.out);
	std::unordered_set<const void *> own_copies;
	for (const VisOp &x : pl->vis_ops) if (x.kind == VIS_VIEW_COPY) own_copies.insert(&x);
	/* (compiler 4) the nodes that only change a value's dtype, run as a pass of their own: the plugin's conversions no other node writes
	 * (fuse_bf16_casts()) and ggml's copies between types. A value's BFloat16 copy written by the node that makes it, or by a generated kernel
	 * of its producer and the cast, is none */
	std::unordered_set<const void *> own_convs;
	for (const VisOp &x : pl->vis_ops) if ((x.kind == VIS_TO_BF16 || x.kind == VIS_TO_F32) && !x.filled) own_convs.insert(&x);
	int conversions = 0;
	for (int k = 0; k < nodes; k++) {
		const ggml_tensor *t = ggml_graph_node(pl->gf, k);
		if (made_nothing.count(t)) continue;
		bool o = own_op(t);
		conversions += (o && own_convs.count(custom_params(t).userdata)) || ((t->op == GGML_OP_CPY || t->op == GGML_OP_CONT) && t->src[0] && t->src[0]->type != t->type);
		concats += t->op == GGML_OP_CONCAT;
		const bool own_copy = o && own_copies.count(custom_params(t).userdata);   /* (compiler 4) a copy of a view own_view_copies() made the plugin's */
		const bool vcopy = ((t->op == GGML_OP_CONT || t->op == GGML_OP_CPY) && t->src[0]->view_src && t->src[0]->view_src->op != GGML_OP_NONE && t->src[0]->type == t->type)
			|| own_copy;   /* (the plugin's copies of views are copies of views too, and not of its own operations: own_nodes counts what ggml's copy did not) */
		view_copies += vcopy;   /* (ternary round 10: copies that only lay a view of a computed tensor out; not an input's or a weight's) */
		own += o && !own_copy;
		/* (compiler round 7) the nodes that compute: what a run launches on a GPU, one kernel each or more (not the views, and not the
		 * nodes that only hold a result of a generated kernel) */
		computing += !no_op(t) && !(o && custom_params(t).userdata == &gen_holder_own);
		/* (compiler 4) element-wise work as ggml's own launch: what fusion, the plugin's kernels or a product's epilogue would have taken in (casts
		 * too; not the copies that only lay a view out, view_copies) */
		switch (t->op) {
		case GGML_OP_ADD: case GGML_OP_SUB: case GGML_OP_MUL: case GGML_OP_DIV: case GGML_OP_SCALE: case GGML_OP_SQR: case GGML_OP_SQRT: case GGML_OP_LOG:
		case GGML_OP_SIN: case GGML_OP_COS: case GGML_OP_UNARY: case GGML_OP_GLU: case GGML_OP_CPY: case GGML_OP_CONT: case GGML_OP_CLAMP:
			elementwise += !no_op(t) && !vcopy; break;
		default: break;
		}
		if (!o && !no_op(t) && !in) parts++;
		if (o) in = false; else if (!no_op(t)) in = true;
	}
	/* (compiler 4) the plans of counts made from a bound's (Plan::Bounded), and their CUDA graphs: captured, replayed */
	long long cplans = 0, ccaps = 0, creps = 0;
	if (pl->bounded) for (auto &kv : pl->bounded->at) { cplans++; ccaps += kv.second->rg_captures; creps += kv.second->rg_replays; }
	char mb[8192];   /* (the fixed fields: about 1.5 KB) */
	snprintf(mb, sizeof mb, "{\"nodes\":%d,\"computing_nodes\":%d,\"concat_nodes\":%d,\"view_copies\":%d,\"elementwise_nodes\":%d,\"conversion_nodes\":%d,\"own_nodes\":%d,\"parts\":%d,\"graph_bytes\":%zu,\"scratch_bytes\":%" PRIu64 ",\"temp_bytes\":%" PRIu64 ",\"temp_fixed_bytes\":%" PRIu64 ",\"temporaries\":%lld,\"fixed_bytes\":%lld,\"held_bytes\":%" PRIu64 ",\"run_graph_exec_bytes\":%" PRIu64 ",\"run_graph_held_bytes\":%" PRIu64 ",\"joined_products\":%d,\"indexed_products\":%d,\"weights_prefetch\":\"%s\",\"weights_prefetch_ms\":%.1f,\"quant_heads\":%d,\"pass_rows\":%lld,\"run_graph_captures\":%lld,\"run_graph_replays\":%lld,\"run_graph_misses\":%lld,\"run_layouts\":%lld,\"run_count_plans\":%lld,\"run_count_graph_captures\":%lld,\"run_count_graph_replays\":%lld,\"run_graph_fails\":%lld,\"run_graph_skips\":%lld,\"run_graph_lets\":%lld,\"run_memory_reads\":%lld,\"run_ggml_graphs_off\":%s,\"run_io_ns\":%lld,\"run_ns\":%lld,\"run_count\":%lld,\"weights_uploaded\":%" PRIu64 ",\"weights_shared\":%" PRIu64 ",\"weights_refilled\":%" PRIu64 ",\"gen_kernels\":%d,\"lowering_conversions\":%u,\"gen_fused\":%d,\"gen_split\":%d,\"gen_result_nodes\":%d}", nodes, computing, concats, view_copies, elementwise, conversions, own, parts, pl->compute_bytes, vis_scratch(pl), pl->temp_bytes, pl->temp_fixed, plan_temps(pl) == UINT64_MAX ? -1LL : (long long)plan_temps(pl), devs[pl->dev].fixed == UINT64_MAX ? -1LL : (long long)devs[pl->dev].fixed, plan_need(pl) - plan_values(pl), devs[pl->dev].cuda ? graph_bytes(pl) : (uint64_t)0, graph_held(pl), pl->joined, pl->indexed, pl->prefetch == 1 ? (!pl->pf_started ? "read ahead after the first run" : !pl->pf->done ? "reading ahead" : "read ahead") : pl->prefetch == 2 ? "not read ahead: more than the process may take" : "none", pl->pf ? pl->pf->us / 1000.0 : 0.0, pl->quant_heads, (long long)pl->pass_rows,
		(long long)pl->rg_captures, (long long)pl->rg_replays, (long long)pl->rg_misses, (long long)pl->layouts, cplans, ccaps, creps, (long long)pl->rg_fails, (long long)pl->graph_skips, (long long)pl->graph_lets, (long long)pl->mem_reads, pl->ggml_graphs_off || pl->ggml_short ? "true" : "false", (long long)pl->io_ns, (long long)pl->all_ns, (long long)pl->nruns, pl->w_uploaded, pl->w_shared, pl->refilled, pl->gen_kernels, pl->lowering_conversions, pl->gen_fused, pl->gen_split, pl->gen_result_nodes);
	/* (round 99) the kernel choices in effect, the options resolved (a recorded plan, sk_graph_plan_json, holds them: a plugin whose defaults
	 * changed, or other autoTune conclusions, give another record). Counters start with run_ (left out of the record) */
	std::string k = "\"kernels\":{\"mmq_from\":{";
	char b[1024];   /* (compiler 4: 256 cut the conversions' line short of casts_fused; 512 the epilogues') */
	bool first = true;
	for (auto &m : pl->mmq_from) { snprintf(b, sizeof b, "%s\"%s\":%lld", first ? "" : ",", ggml_type_name((ggml_type)m.first), (long long)m.second); k += b; first = false; }
	snprintf(b, sizeof b, "},\"q2s_rows\":\"%lld:%lld\",\"q4k_mma_rows\":\"%lld:%lld\",\"awq_mmq_from\":%lld,\"quant_head\":%s,\"quant_head_sigmas\":%g,\"f16_sums\":%s,\"q4k_mma_sums\":\"%s\",", (long long)pl->q2s_from, (long long)pl->q2s_to, (long long)pl->mma_from, (long long)pl->mma_to,
		(long long)pl->awq_mmq_from, pl->quant_head ? "true" : "false", (double)pl->quant_head_sigmas, pl->f16_sums ? "true" : "false", pl->q4k_ordered ? "ordered" : "atomic");
	k += b;
	snprintf(b, sizeof b, "\"conv2d_kernel\":\"%s\",\"conv_implicit\":%d,\"conv_staged\":%d,\"conv_bf16\":%d,\"matmul_views\":%d,\"matmul_bf16_weights\":%d,\"casts_fused\":%d,\"gelu_colsums\":%d,\"softmax_fused\":%d,\"softmax_recomputed\":%d,\"scores_bf16\":%d,\"softmax_bf16_only\":%d,\"attn_fw\":%d,\"colsum_bf16\":%d,\"attn_grad_bf16\":%d,\"matmul_adds\":%d,\"epilogue_adds\":%d,\"epilogue_scales\":%d,\"epilogue_narrows\":%d,\"matmul_permuted\":%d,\"view_copies_own\":%d,\"adamw_scaled\":%d,\"widened_inputs\":%d,\"attn_bf16\":%d,\"attn_scaled\":%d,\"vision\":\"%d%d%d%d%d%d%d%d\",\"attn_decode\":%s,", pl->vis_conv_kind == 1 ? "gemm" : pl->vis_conv_kind == 2 ? "implicit" : "by shape",
		pl->conv_implicit, pl->conv_staged, pl->conv_bf16, pl->matmul_views, pl->matmul_bf16_weights, pl->casts_fused, pl->gelu_colsums, pl->softmax_fused, pl->softmax_recomputed, pl->scores_bf16, pl->softmax_bf16_only, pl->attn_fw_used, pl->colsum_bf16, pl->attn_grad_bf16, pl->matmul_adds, pl->epilogue_adds, pl->epilogue_scales, pl->epilogue_narrows, pl->matmul_permuted, pl->view_copies_own, pl->adamw_scaled, pl->widened_inputs, pl->attn_bf16, pl->attn_scaled, pl->vis_conv, pl->vis_norm, pl->vis_up, pl->vis_attn, pl->vis_linear, pl->vis_attn_grad, pl->vis_ce, pl->vis_conv_grad, pl->attn_decode ? "true" : "false");
	k += b;
	snprintf(b, sizeof b, "\"multi_tensor\":{\"adamw\":[%d,%d],\"sumsq\":[%d,%d],\"to_bf16\":[%d,%d]},", pl->mt_adamw[0], pl->mt_adamw[1], pl->mt_sumsq[0], pl->mt_sumsq[1], pl->mt_casts[0], pl->mt_casts[1]);
	k += b;
	snprintf(b, sizeof b, "\"tanh\":\"%s\",\"slots\":\"%d%d\",\"add_norm\":%s,\"run_graph\":%s,\"map_lookups\":%s,", pl->tanh_own_used ? "own" : "ggml", pl->conv_slots, pl->gdn_slots, pl->add_norm ? "true" : "false", pl->run_graph ? "true" : "false", pl->map_lookups ? "true" : "false");
	k += b;
	/* the device's Float32 product class (product_class(): in the record, so a plan made on another class is another plan), where it came from and
	 * the probes that had to be tried again (run_: not in the record) */
	const Dev *dv = pl->dev >= 0 ? &devs[pl->dev] : nullptr;
	snprintf(b, sizeof b, "\"f32_products\":{\"precision\":\"%s\",\"chunk_rows\":%d}},\"run_f32_class_from\":\"%s\",\"run_f32_probe_retries\":%d,\"run_input_copies\":%lld,\"run_result_reads\":%lld,\"run_binding_analyses\":%lld",
		!dv ? "highest" : dv->precision ? sk_precision_name((sk_precision)dv->precision) : "below medium", dv ? dv->chunk_rows : 0, dv && !dv->cpu ? dv->class_from : "cpu", dv ? dv->probe_retries : 0, (long long)pl->last_sets, (long long)pl->last_reads, (long long)pl->bind_analyses);
	k += b;
	if (pl->op_prof) {   /* (archs round 11) SKEIN_GGML_OP_TIMES: run_op_total_ns of all and the 14 costliest "<skein op> > <ggml op> <type>" as [name, nodes, ns] (the nodes of every run, their time summed) */
		std::vector<std::pair<int64_t, std::string>> v;
		for (auto &e : pl->op_times) v.push_back({ e.second.second, "[\"" + e.first + "\"," + std::to_string(e.second.first) + "," + std::to_string(e.second.second) + "]" });
		std::sort(v.rbegin(), v.rend());
		int64_t total = 0;
		for (auto &e : pl->op_times) total += e.second.second;
		k += ",\"run_op_total_ns\":" + std::to_string(total) + ",\"run_op_times\":[";
		for (size_t i = 0; i < v.size() && i < 14; i++) k += (i ? "," : "") + v[i].second;
		k += "]";
	}
	if (pl->bounded) {   /* (compiler round 4) a plan made for a bound: its range. (Not the plans of other counts made from it, nor their time: plan_info is
		                  * the plan's, the same in every process: tests/ggml/plan_same_twice.phpt) */
		snprintf(b, sizeof b, ",\"bound\":{\"tokens\":[%lld,%lld]}", (long long)pl->p->n_lo, (long long)pl->p->n_hi);
		k += b;
	}
	k += "}";
	/* (compiler 4) the translation's own conversions by the step's operation (lowering_conversions: what libskein's compute-dtypes pass has left),
	 * into buf on its own: the kernels' part is left out whole where it does not fit */
	std::string lc = "\"lowering_conversions_by\":{";
	first = true;
	for (auto &c : pl->lowering_conv_by) { lc += (first ? "\"" : ",\"") + c.first + "\":" + std::to_string(c.second); first = false; }
	lc += "}";
	/* (compiler 4) the whole object, or where it does not fit, n - 1 bytes of it: a full buffer, and the caller asks again with more room
	 * (sk_backend.plan_info). The kernels' part was left out without a word where it did not fit (4 KB: a plan with many kernels) */
	std::string s = mb;
	if (s.size() > 1) { s.pop_back(); s += "," + lc + "," + k; }   /* (k closes the object) */
	if (!n) return;
	size_t w = std::min(s.size(), n - 1);
	memcpy(buf, s.data(), w);
	buf[w] = 0;
}

/* SKEIN_GGML_OP_TIMES=2: a plan's costliest nodes by Skein operation, to stderr as it is freed (the stages of a placement hold their plan_info back) */
static void op_times_report(Plan *pl)
{
	const char *e = getenv("SKEIN_GGML_OP_TIMES");
	if (!e || e[0] != '2' || !pl->op_prof || pl->op_times.empty() || pl->nruns == 0) return;
	std::vector<std::pair<int64_t, std::string>> v;
	int64_t total = 0;
	for (auto &o : pl->op_times) { total += o.second.second; v.push_back({ o.second.second, o.first + " x" + std::to_string(o.second.first / pl->nruns) }); }
	std::sort(v.rbegin(), v.rend());
	fprintf(stderr, "ggml op times: plan on %s, %lld runs, %.2f ms a run in its nodes\n", pl->dev >= 0 ? devs[pl->dev].name.c_str() : "?", (long long)pl->nruns, total / 1e6 / pl->nruns);
	for (size_t i = 0; i < v.size() && i < 12; i++) fprintf(stderr, "ggml op times:   %-44s %8.3f ms a run\n", v[i].second.c_str(), v[i].first / 1e6 / pl->nruns);
}

void g_free(void *, void *plan) { DevLock dl(((Plan *)plan)->dev); std::lock_guard<std::recursive_mutex> lk(g_mu); op_times_report((Plan *)plan); delete (Plan *)plan; }

sk_status g_run(void *, void *plan, const DLManagedTensorVersioned *const *, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs)
{
	DevLock dl(((Plan *)plan)->dev);
	std::lock_guard<std::recursive_mutex> lk(g_mu);
	Plan *ip = nullptr;
	if (sk_status st = instance((Plan *)plan, inputs, &ip); st != SK_OK) return st;
	return run_plan(ip, inputs, scalars, outputs);
}
/* (compiler 4) sk_backend.ready: the plan of these inputs' count made (instance()); on a CUDA device the plan run until a run is replayed from its CUDA
 * graph or has captured it (the plugin's run graph: a new key computed directly, captured at its next run), three runs at most; a plan without
 * the plugin's run graph runs twice (ggml-cuda's own graphs: captured at the second run of unchanged nodes). Elsewhere nothing runs. A graph is made
 * ready only within the device's graph budget as it stands (and with runs 0, only the plan): a preparation never lets go of a graph that is held (graph_make_room() lets go of the
 * least recently run; a Generator's 70 counts of the 8B's ladder, made ready smallest first, let its decode counts' graphs go for its largest) */
sk_status g_ready(void *, void *plan, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs, int runs)
{
	Plan *ip = nullptr;
	{
		DevLock dl(((Plan *)plan)->dev);
		std::lock_guard<std::recursive_mutex> lk(g_mu);
		if (sk_status st = instance((Plan *)plan, inputs, &ip); st != SK_OK) return st;
		if (!devs[ip->dev].cuda || !runs) return SK_OK;
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (ip->rg_exec.empty()) {
			std::lock_guard<std::mutex> gl(graph_mu);
			uint64_t held = 0;
			for (Plan *o : graph_plans) if (o->dev == ip->dev) held += graph_held(o);
			if (held + graph_bytes(ip) > (ip->graph_budget ? ip->graph_budget : GRAPH_BUDGET)) return SK_OK;
		}
#endif
	}
	for (int k = 0; k < 3; k++) {
		const int64_t was = ip->rg_captures + ip->rg_replays;
		if (sk_status st = g_run(nullptr, plan, params, inputs, scalars, outputs); st != SK_OK) return st;
		if (ip->rg_captures + ip->rg_replays > was || (ip->rg_ok <= 0 && k == 1)) break;
	}
	return SK_OK;
}
sk_status g_run_deferred(void *, void *plan, const DLManagedTensorVersioned *const *, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs)
{
	DevLock dl(((Plan *)plan)->dev);
	std::lock_guard<std::recursive_mutex> lk(g_mu);
	Plan *ip = nullptr;
	if (sk_status st = instance((Plan *)plan, inputs, &ip); st != SK_OK) return st;
	return run_plan(ip, inputs, scalars, outputs, true);
}

/* asynchronous runs: a worker thread per device runs that device's runs in order (a device runs one graph at a time; the devices compute at the same
 * time) and completes them; a run that fails is handed back (SK_E_UNSUPPORTED), and libskein makes it again synchronously, where the error is worded
 * on the caller's thread */
struct ARun { Plan *p; const DLManagedTensorVersioned *const *inputs; const sk_scalar *scalars; DLManagedTensorVersioned **outputs; uint32_t nout; sk_completion *done; };
struct AQ { std::mutex mu; std::condition_variable cv; std::deque<ARun> q; bool started = false; };
AQ &aq_get(int dev) { static AQ *a = new AQ[MAX_DEVS]; return a[dev >= 0 && dev < MAX_DEVS ? dev : 0]; }   /* (never destroyed: the detached workers wait on them until the process ends) */

void aq_worker(int dev)
{
	for (;;) {
		ARun r;
		{
			AQ &a = aq_get(dev);
			std::unique_lock<std::mutex> lk(a.mu);
			a.cv.wait(lk, [&a] { return !a.q.empty(); });
			r = a.q.front();
			a.q.pop_front();
		}
		std::vector<bool> given(r.nout);
		for (uint32_t k = 0; k < r.nout; k++) given[k] = r.outputs[k] != nullptr;
		sk_status st;
		{
			DevLock dl(r.p->dev);
			std::lock_guard<std::recursive_mutex> lk(g_mu);
			Plan *ip = nullptr;
			st = instance(r.p, r.inputs, &ip);
			if (st == SK_OK) st = run_plan(ip, r.inputs, r.scalars, r.outputs);
			if (st != SK_OK) for (uint32_t k = 0; k < r.nout; k++) if (!given[k] && r.outputs[k]) { if (r.outputs[k]->deleter) r.outputs[k]->deleter(r.outputs[k]); r.outputs[k] = nullptr; }
		}
		host->complete(r.done, st == SK_OK ? SK_OK : SK_E_UNSUPPORTED, nullptr);
	}
}

sk_status g_run_async(void *, void *plan, const DLManagedTensorVersioned *const *, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs, sk_completion *done)
{
	Plan *p = (Plan *)plan;
	AQ &a = aq_get(p->dev);
	std::lock_guard<std::mutex> lk(a.mu);
	if (!a.started) {
		try { std::thread(aq_worker, p->dev).detach(); } catch (...) { return SK_E_UNSUPPORTED; }
		a.started = true;
	}
	a.q.push_back(ARun{ p, inputs, scalars, outputs, p->p ? p->p->noutputs : 0, done });
	a.cv.notify_one();
	return SK_OK;
}

sk_status g_transfer(void *, const DLManagedTensorVersioned *src, const char *dst_device, DLManagedTensorVersioned **out)
{
	GT *sg = gt_of(src);
	int64_t first = 0;
	GT *vg = sg ? nullptr : gt_view_of(src, &first);   /* (round 103: rows of a device tensor, a pipeline piece's) */
	int d = dev_by_name(dst_device);
	DevLock dl(sg ? sg->dev : vg ? vg->dev : -1, d);
	std::lock_guard<std::recursive_mutex> lk(g_mu);
	gt_wait_w(sg);
	gt_wait_w(vg);
	if (sg && sg->layout != LAYOUT_PLAIN) gt_wait(sg);   /* (transposed in place to be read) */
	if (sg) if (sk_status le = box_raise(sg->box.lock(), sg->owner)) return le;   /* (an error of the deferred run that wrote it, found by the wait) */
	if (vg) if (sk_status le = box_raise(vg->box.lock(), vg->owner)) return le;
	if (d >= 0) {   /* into ggml memory: from the host or from a ggml device */
		int dt;
		sk_dtype sd;
		if (sk_dtype_from_dlpack(src->dl_tensor.dtype, &sd) != SK_OK) return fail(SK_E_UNSUPPORTED, "ggml: a tensor of a DLPack dtype it does not know");
		dt = sd;
		if (gtype(dt) == GGML_TYPE_COUNT) return fail(SK_E_UNSUPPORTED, "ggml: no ggml type for dtype %d", dt);
		/* (compiler round 20, issue #24) a host tensor of one element repeated (a broadcast view: every stride 0) is written in the device's memory a piece
		 * at a time: zeroed state made on its device, never whole in host memory (32 slots of a 27B's state, 26 GB, were) */
		bool repeated = !sg && src->dl_tensor.device.device_type == kDLCPU && src->dl_tensor.strides && src->dl_tensor.ndim <= SK_MAX_NDIM && src->dl_tensor.dtype.bits % 8 == 0;
		for (int i = 0; repeated && i < src->dl_tensor.ndim; i++) if (src->dl_tensor.shape[i] > 1 && src->dl_tensor.strides[i] != 0) repeated = false;
		if (src->dl_tensor.ndim > SK_MAX_NDIM || (!repeated && !contiguous(src->dl_tensor))) return fail(SK_E_UNSUPPORTED, "ggml: a tensor with gaps");
		GT *n = gt_new(d, dt, src->dl_tensor.ndim, src->dl_tensor.shape);
		if (!n) return fail(SK_E_OUT_OF_MEMORY, "ggml: no memory on %s", dst_device);
		if (repeated) {
			const size_t es = ggml_type_size(n->t->type), total = ggml_nbytes(n->t);   /* (the element as the plugin holds it: an Int64 as Int32) */
			const uint8_t *e = (const uint8_t *)src->dl_tensor.data + src->dl_tensor.byte_offset;
			if (total != (size_t)numel(src->dl_tensor) * es || (held(dt) == dt && es != (size_t)src->dl_tensor.dtype.bits / 8 * src->dl_tensor.dtype.lanes)) { n->m.deleter(&n->m); return fail(SK_E_UNSUPPORTED, "ggml: a tensor with gaps"); }
			std::vector<uint8_t> piece(std::min<size_t>(total, std::max<size_t>(es, ((size_t)16 << 20) / es * es)));
			if (held(dt) == dt) memcpy(piece.data(), e, es); else convert_rows(dt, e, held(dt), piece.data(), 1, 1);
			for (size_t o = es; o < piece.size(); o += es) memcpy(piece.data() + o, piece.data(), es);
			for (size_t o = 0; o < total; o += piece.size()) ggml_backend_tensor_set(n->t, piece.data(), o, std::min(piece.size(), total - o));
		} else
		if (sg) { ggml_backend_tensor_copy(sg->t, n->t); n->layout = sg->layout; }
		else if (src->dl_tensor.device.device_type == kDLCPU) {
			set_held(n->t, dt, (const uint8_t *)src->dl_tensor.data + src->dl_tensor.byte_offset, last_dim(src->dl_tensor));
		} else { n->m.deleter(&n->m); return SK_E_UNSUPPORTED; }
		/* (compiler 4) the range of integers uploaded from the host, as a run's proven range is kept (round 96): a later run that takes rows by them
		 * (or by rows of them, a pipeline piece's) need not read them back to check them. From a device tensor: its range */
		if (sg) { n->ranged = sg->ranged; n->rlo = sg->rlo; n->rhi = sg->rhi; }
		else if ((src->dl_tensor.dtype.code == kDLInt || src->dl_tensor.dtype.code == kDLUInt) && src->dl_tensor.dtype.lanes == 1 && numel(src->dl_tensor) > 0
		         && (src->dl_tensor.dtype.bits == 8 || src->dl_tensor.dtype.bits == 16 || src->dl_tensor.dtype.bits == 32 || src->dl_tensor.dtype.bits == 64)) {
			const std::vector<int64_t> v = repeated ? std::vector<int64_t>() : read_i64s(src);
			int64_t lo = 0, hi = 0;
			if (repeated) {   /* (one element: its value) */
				const uint8_t *e = (const uint8_t *)src->dl_tensor.data + src->dl_tensor.byte_offset;
				const bool u = src->dl_tensor.dtype.code == kDLUInt;
				switch (src->dl_tensor.dtype.bits) {
				case 64: memcpy(&lo, e, 8); break;
				case 32: { int32_t x; memcpy(&x, e, 4); lo = u ? (int64_t)(uint32_t)x : x; break; }
				case 16: { int16_t x; memcpy(&x, e, 2); lo = u ? (int64_t)(uint16_t)x : x; break; }
				default: lo = u ? (int64_t)e[0] : (int64_t)(int8_t)e[0]; break;
				}
				hi = lo;
			} else {
				lo = hi = v[0];
				for (int64_t x : v) { lo = std::min(lo, x); hi = std::max(hi, x); }
			}
			n->ranged = true; n->rlo = lo; n->rhi = hi;
		}
		*out = &n->m;
		return SK_OK;
	}
	/* to the host: a malloc'd copy */
	struct HostT { DLManagedTensorVersioned m; int64_t shape[SK_MAX_NDIM], strides[SK_MAX_NDIM]; void *mem; };
	const DLTensor &sd = src->dl_tensor;
	if (!sg && !strcmp(dst_device, "cpu") && sd.device.device_type == kDLExtDev && sd.device.device_id >= DEV_BASE && sd.device.device_id < DEV_BASE + (int)devs.size()
		&& numel(sd) == 0 && sd.ndim <= SK_MAX_NDIM) {   /* (no elements: a view of no memory of ours, which gt_of() cannot find) */
		HostT *h = new HostT();
		h->mem = malloc(1);
		h->m.version = { DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION };
		h->m.dl_tensor = sd;
		for (int i = 0; i < sd.ndim; i++) h->shape[i] = sd.shape[i];
		h->m.dl_tensor.data = h->mem;
		h->m.dl_tensor.byte_offset = 0;
		h->m.dl_tensor.device = { kDLCPU, 0 };
		h->m.dl_tensor.shape = h->shape;
		h->m.dl_tensor.strides = nullptr;
		h->m.manager_ctx = h;
		h->m.deleter = [](DLManagedTensorVersioned *m) { HostT *x = (HostT *)m->manager_ctx; free(x->mem); delete x; };
		*out = &h->m;
		return SK_OK;
	}
	if (vg && !strcmp(dst_device, "cpu")) {
		const int64_t n = numel(sd);
		const size_t gs = ggml_type_size(vg->t->type), es = (size_t)sd.dtype.bits / 8;
		std::vector<uint8_t> b((size_t)n * gs);
		if (n && !staged_get(vg->dev, vg->t, b.data(), (size_t)first * gs, b.size())) ggml_backend_tensor_get(vg->t, b.data(), (size_t)first * gs, b.size());
		HostT *h = new HostT();
		h->mem = malloc(n ? (size_t)n * es : 1);
		if (held(vg->dt) == vg->dt) memcpy(h->mem, b.data(), b.size());
		else from_held(vg->dt, b.data(), h->mem, n, last_dim(sd));
		h->m.version = { DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION };
		h->m.dl_tensor = sd;
		for (int i = 0; i < sd.ndim; i++) h->shape[i] = sd.shape[i];
		h->m.dl_tensor.data = h->mem;
		h->m.dl_tensor.byte_offset = 0;
		h->m.dl_tensor.device = { kDLCPU, 0 };
		h->m.dl_tensor.shape = h->shape;
		h->m.dl_tensor.strides = nullptr;
		h->m.manager_ctx = h;
		h->m.deleter = [](DLManagedTensorVersioned *m) { HostT *x = (HostT *)m->manager_ctx; free(x->mem); delete x; };
		*out = &h->m;
		return SK_OK;
	}
	if (!sg || strcmp(dst_device, "cpu")) return SK_E_UNSUPPORTED;
	HostT *h = new HostT();
	if (sg->layout != LAYOUT_PLAIN) { heads_transpose(sg->t, sg->dev); sg->layout = LAYOUT_PLAIN; }   /* its meaning, in its own order */
	/* (0.1.0-beta2) the packed integers' rows start on a byte (get_held() writes them so): the bytes and strides of that layout (the dense size was
	 * a byte short per odd row, written past the end) */
	const size_t laid = (size_t)packed_strides(sg->dt, src->dl_tensor.ndim, src->dl_tensor.shape, h->strides);
	size_t bytes = held(sg->dt) == sg->dt ? ggml_nbytes(sg->t) : laid;
	h->mem = calloc(1, bytes ? bytes : 1);   /* (zeroed: a packed row's padding is 0, as the reference backend's) */
	get_held(sg->t, sg->dt, h->mem, last_dim(src->dl_tensor), sg->dev);
	h->m = sg->m;
	h->m.dl_tensor.ndim = src->dl_tensor.ndim;
	h->m.dl_tensor.dtype = src->dl_tensor.dtype;
	for (int i = 0; i < src->dl_tensor.ndim; i++) h->shape[i] = src->dl_tensor.shape[i];
	h->m.dl_tensor.data = h->mem;
	h->m.dl_tensor.byte_offset = 0;
	h->m.dl_tensor.device = { kDLCPU, 0 };
	h->m.dl_tensor.shape = h->shape;
	h->m.dl_tensor.strides = h->strides;
	h->m.manager_ctx = h;
	h->m.deleter = [](DLManagedTensorVersioned *m) { HostT *x = (HostT *)m->manager_ctx; free(x->mem); delete x; };
	*out = &h->m;
	return SK_OK;
}

sk_status g_copy(void *, DLManagedTensorVersioned *dst, const DLManagedTensorVersioned *src)
{
	GT *dg = gt_of(dst), *sg = gt_of(src);
	DevLock dl(dg ? dg->dev : -1, sg ? sg->dev : -1);
	std::lock_guard<std::recursive_mutex> lk(g_mu);
	if (!dg && !sg) return SK_E_UNSUPPORTED;
	gt_wait(dg); gt_wait_w(sg);
	if (sg && sg->layout != LAYOUT_PLAIN) gt_wait(sg);
	if (sg) if (sk_status le = box_raise(sg->box.lock(), sg->owner)) return le;
	if (dg) dg->ranged = false;
	gt_written(dg);
	if (dg && sg) { if (ggml_nbytes(dg->t) != ggml_nbytes(sg->t)) return SK_E_UNSUPPORTED; ggml_backend_tensor_copy(sg->t, dg->t); dg->layout = sg->layout; return SK_OK; }
	if (sg && sg->layout != LAYOUT_PLAIN) { heads_transpose(sg->t, sg->dev); sg->layout = LAYOUT_PLAIN; }
	if (dg) dg->layout = LAYOUT_PLAIN;
	GT *gt = dg ? dg : sg;
	const DLManagedTensorVersioned *h = dg ? src : dst;
	if (h->dl_tensor.device.device_type != kDLCPU || !contiguous(h->dl_tensor)) return SK_E_UNSUPPORTED;
	uint8_t *hp = (uint8_t *)h->dl_tensor.data + h->dl_tensor.byte_offset;
	if (dg) set_held(dg->t, gt->dt, hp, last_dim(h->dl_tensor));
	else get_held(sg->t, gt->dt, hp, last_dim(h->dl_tensor), sg->dev);
	return SK_OK;
}

bool g_claims(void *, const sk_program *p, uint32_t step, char *why, size_t whylen) { return claims_step(p, step, why, whylen); }
bool g_runs_kernels(void *, const char *device, char *why, size_t whylen) { return kernels_on_device(device ? dev_by_name(device) : -1, why, whylen); }

/* (compiler round 4) sk_backend.own_steps: the program translated for its device as supports() does, the steps of the operations the
 * translation computes as one noted (Tr::argmax) */
uint32_t g_own_steps(void *, const sk_program *p, uint8_t *taken)
{
	if (devs.empty() || !p->nsteps) return 0;
	int d = p->device ? dev_by_name(p->device) : -1;
	if (d < 0) { std::vector<int> o = preferred_devs(); if (o.empty()) return 0; d = o[0]; }
	std::vector<uint8_t> m(p->nsteps, 0);
	Plan pl;
	pl.dev = d;
	char w[400] = "";
	tl_own_steps = &m;
	translate(&pl, p, true, w, sizeof w);
	tl_own_steps = nullptr;
	uint32_t n = 0;
	for (uint32_t i = 0; i < p->nsteps; i++) if (m[i]) { taken[i] = 1; n++; }
	return n;
}

/* (compiler 4) sk_backend.compute_dtypes: the program translated for its device as g_own_steps() does, the conversions its steps' translation
 * makes noted (typed_note()): the translation is the one account of what its operations compute in */
uint32_t g_compute_dtypes(void *, const sk_program *p, int32_t *dts)
{
	if (devs.empty() || !p->nsteps) return 0;
	int d = p->device ? dev_by_name(p->device) : -1;
	if (d < 0) { std::vector<int> o = preferred_devs(); if (o.empty()) return 0; d = o[0]; }
	std::vector<int32_t> m(p->nsteps, -1);
	Plan pl;
	pl.dev = d;
	char w[400] = "";
	tl_compute_dts = &m;
	translate(&pl, p, true, w, sizeof w);
	tl_compute_dts = nullptr;
	uint32_t n = 0;
	for (uint32_t i = 0; i < p->nsteps; i++) if (m[i] >= 0 && m[i] != p->steps[i].dtype) { dts[i] = m[i]; n++; }
	return n;
}

/* the patterns the plugin runs as one (placement keeps each in one stage and asks about it whole): the argmax as skein_std writes it,
 * cast(-max(-where(equal(x, max(x)), iota, n))) — the steps from the first max to the cast, the iota's chain included (Tr::argmax) */
void g_units(void *, const sk_program *p, int32_t *unit_of)
{
	auto is = [&](int32_t k, int op) { return k >= 0 && p->steps[k].kind == SK_STEP_OP && p->steps[k].op == op; };
	for (uint32_t i = 0; i < p->nsteps; i++) {
		if (!is((int32_t)i, SKOP_CAST)) continue;
		const sk_step &c = p->steps[i];
		int32_t n1 = c.operands[0];
		if (!is(n1, SKOP_NEG)) continue;
		int32_t mx = p->steps[n1].operands[0];
		if (!is(mx, SKOP_MAX)) continue;
		int32_t n2 = p->steps[mx].operands[0];
		if (!is(n2, SKOP_NEG)) continue;
		int32_t wh = p->steps[n2].operands[0];
		if (!is(wh, SKOP_WHERE) || !is(p->steps[wh].operands[0], SKOP_EQUAL)) continue;
		int32_t eq = p->steps[wh].operands[0], m1 = p->steps[eq].operands[1];
		if (!is(m1, SKOP_MAX) || p->steps[m1].operands[0] != p->steps[eq].operands[0]) continue;
		std::vector<int32_t> g{ (int32_t)i, n1, mx, n2, wh, eq, m1 };
		int32_t ix = p->steps[wh].operands[1];
		while (is(ix, SKOP_RESHAPE)) { g.push_back(ix); ix = p->steps[ix].operands[0]; }
		if (!is(ix, SKOP_ARANGE)) continue;
		g.push_back(ix);
		if (p->steps[wh].noperands > 2 && p->steps[p->steps[wh].operands[2]].kind == SK_STEP_OP && p->steps[p->steps[wh].operands[2]].op == SKOP_CONSTANT) g.push_back(p->steps[wh].operands[2]);
		for (int32_t k : g) unit_of[k] = (int32_t)i;
	}
	/* (archs round 6) the indexed products of a mixture, which Tr::step runs as ggml_mul_mat_id over the weights as they are (no gathered copy), as
	 * mul_mat_id_of() says for the program's device (libskein asks with the numerics resolved for it): a placement folds a gather only where it is such
	 * a group (asked of the plugin, not guessed from the program's shape), and keeps it in one stage. (cleanup) This was a second, looser copy of the
	 * lowering's condition: it ignored the activation, so under 'exact' it said folded where ggml-cuda gathers and dequantises the chosen experts */
	int d = p->device ? dev_by_name(p->device) : -1;
	if (d < 0) { std::vector<int> o = preferred_devs(); d = o.empty() ? -1 : o[0]; }
	for (uint32_t i = 0; i < p->nsteps; i++) {
		if (!mul_mat_id_of(p, i, d)) continue;
		const int32_t pm = p->steps[i].operands[1], ct = p->steps[pm].operands[0], tk = is(ct, SKOP_CAST) ? p->steps[ct].operands[0] : ct;
		if (unit_of[tk] >= 0 || unit_of[pm] >= 0 || unit_of[i] >= 0) continue;
		/* (cleanup) with the activation's Q8_1 quantisation it reads: the lowering hands its source to ggml_mul_mat_id (which quantises it itself), so the
		 * pair is part of what runs as one. Asked apart from it (a placement asks whether a group runs, its other operands inputs), the product was no
		 * indexed one and its gather of 2^31 elements or more refused: "No target of the placement can run the operation 'take'". A quantisation that
		 * several products read (gate and up) makes them one group */
		const int32_t a = p->steps[i].operands[0], q = is(a, SKOP_CAST) ? p->steps[a].operands[0] : -1;
		const bool pair = is(q, SKOP_CAST) && p->steps[q].dtype == SK_Q8_1;
		const int32_t u = pair && unit_of[a] >= 0 ? unit_of[a] : (int32_t)i;
		unit_of[tk] = unit_of[pm] = unit_of[i] = u;
		if (ct != tk) unit_of[ct] = u;
		if (pair) unit_of[a] = unit_of[q] = u;
	}
	/* random numbers (philox_as_floats): philox with its shifts, their scalars' casts and the casts to floats, which the plugin computes as one */
	for (uint32_t i = 0; i < p->nsteps; i++) {
		if (!is((int32_t)i, SKOP_PHILOX) || !philox_as_floats(p, i)) continue;
		unit_of[i] = (int32_t)i;
		for (uint32_t r = i + 1; r < p->nsteps; r++) {
			if (!is((int32_t)r, SKOP_BITWISE_RIGHT_SHIFT) || p->steps[r].operands[0] != (int32_t)i) continue;
			unit_of[r] = (int32_t)i;
			for (int32_t k = p->steps[r].operands[1]; is(k, SKOP_CAST); k = p->steps[k].operands[0]) unit_of[k] = (int32_t)i;
			for (uint32_t c = r + 1; c < p->nsteps; c++) if (is((int32_t)c, SKOP_CAST) && p->steps[c].operands[0] == (int32_t)r) unit_of[c] = (int32_t)i;
		}
	}
}

/* ggml_gallocr_reserve_n_size(), but false where ggml's allocator gives up (GGML_ASSERT "out of free blocks": it aborts the process). The
 * allocator only plans here (no memory is allocated) and starts every plan from scratch, so leaving it by longjmp from ggml's abort callback
 * leaves nothing behind. But a buffer the graph outgrows is freed and left NULL, and the layout is this graph's: an allocator that is to place
 * a graph after it is reserved again first (compile_back() does), or the measure is made with one of its own */
thread_local jmp_buf *measure_jmp = nullptr;
void measure_abort(const char *) { if (measure_jmp) longjmp(*measure_jmp, 1); }
bool measure_values(ggml_gallocr_t ga, ggml_cgraph *gf, const int *nodes, const int *leafs, size_t *sizes)
{
#ifndef NDEBUG
	{   /* (compiler 4) never a device's shared allocator: the plan that ran last would be placed in the freed buffer at its next run */
		std::lock_guard<std::recursive_mutex> lk(g_mu);
		for (auto &kv : shared_allocs) if (auto a = kv.second.lock()) assert(a->ga != ga && "measure_values() on a device's shared allocator");
	}
#endif
	jmp_buf jb;
	ggml_abort_callback_t was = ggml_set_abort_callback(measure_abort);
	bool ok = true;
	measure_jmp = &jb;
	if (setjmp(jb) == 0) ggml_gallocr_reserve_n_size(ga, gf, nodes, leafs, sizes);
	else ok = false;
	measure_jmp = nullptr;
	ggml_set_abort_callback(was);
	return ok;
}

BoundMark::BoundMark(Plan *pl)
{
	for (ggml_context *c : { pl->wctx, pl->ictx, pl->lctx })   /* (weights and inputs: memory of their own, made after the measure) */
		for (ggml_tensor *t = c ? ggml_get_first_tensor(c) : nullptr; t; t = ggml_get_next_tensor(c, t)) if (!t->data && !t->view_src) { t->data = lazy_mark; marked.push_back(t); }
	for (auto &d : pl->declared_bound) {   /* (compiler round 14) results the first run computes in an input's memory: no value of the graph's */
		if (d.first->data) continue;
		d.first->data = lazy_mark; marked.push_back(d.first);
		if (d.second && d.first->op == GGML_OP_CONT) { d.first->op = GGML_OP_NONE; copies.push_back(d.first); }
	}
}


/* what a plan needs on its device besides the tensors it is given: its weights (those another plan holds as well: it needs them there), its own
 * inputs (small ones, made here) and the graph's values as ggml's allocator lays them out (exact: the allocator's own measure) */
/* (widen round 12) the scratch memory the plan's own kernels ask for on its device (vision.cu: staged columns, partial sums), outside the graph's
 * memory: the largest of its operations'. The device's buffer is shared by its plans, as the graph's memory is */
static uint64_t vis_scratch(const Plan *pl)
{
	uint64_t b = 0;
#ifdef SKEIN_GGML_CUDA_KERNELS
	for (const VisOp &op : pl->vis_ops) b = std::max<uint64_t>(b, skein_vision_scratch_need(&op));
#else
	(void)pl;
#endif
	return b;
}

/* the graph's values and its own kernels' scratch: the part of a plan's memory its device's plans share (plan_memory_shared) */
static uint64_t plan_values(const Plan *pl) { return pl->compute_bytes + vis_scratch(pl); }

uint64_t plan_need(const Plan *pl)
{
	uint64_t b = plan_values(pl);   /* (not its temporaries: the pools hold them for every plan of the device, plan_temps(); plan_memory_kinds() reports them apart) */
	for (ggml_context *c : { pl->wctx, pl->ictx })
		for (ggml_tensor *t = c ? ggml_get_first_tensor(c) : nullptr; t; t = ggml_get_next_tensor(c, t)) {
			if (t->data == lazy_mark || pl->pinned_w.count(t)) continue;
			/* (widen round 13) what the tensor takes in its buffer (padded_size()) */
			if (t->buffer) b += padded_size(ggml_backend_buffer_get_type(t->buffer), t);
			else if (pl->begun && pl->be) b += padded_size(ggml_backend_get_default_buffer_type(pl->be), t);   /* (views too: a view has its source's buffer once that is allocated, and is counted above) */   /* (decision 45: a plan begun, its tensors in no buffer yet: as the device's buffer will hold them) */
			else b += ggml_nbytes(t);
		}
	return b;
}

sk_status g_plan_memory(void *, void *plan, uint64_t *bytes) { *bytes = plan_need((Plan *)plan); return SK_OK; }

/* (widen round 12) step_workspace(): what each step's translation makes on the device besides its results (a check translation of the program, as
 * supports() makes: tensors without memory), and its own kernels' scratch (vision.cu). A step it cannot make: UINT64_MAX */
sk_status g_step_workspace(void *, const sk_program *p, const char *device, uint64_t *bytes, uint64_t *scratch, uint64_t *graph_bytes, uint64_t *own_bytes)
{
	const int d = device ? dev_by_name(device) : -1;
	if (d < 0 || !devs[d].dev) return SK_E_UNSUPPORTED;
	std::vector<uint64_t> ws, sc;
	{
		Plan pl;
		pl.dev = d;
		pl.step_ws = &ws;
		pl.step_scratch = &sc;
		uint64_t gb = 0, own = 0;
		pl.step_graph = &gb;
		pl.step_own = &own;
		char w[400] = "";
		translate(&pl, p, true, w, sizeof w);   /* (false where an output is not made: the steps that were made are measured) */
		if (graph_bytes) *graph_bytes = gb;
		if (own_bytes) *own_bytes = own;
	}
	if (ws.size() != p->nsteps) return SK_E_UNSUPPORTED;   /* (the translation stopped before its steps) */
	memcpy(bytes, ws.data(), ws.size() * sizeof(uint64_t));
	if (scratch) memcpy(scratch, sc.data(), sc.size() * sizeof(uint64_t));
	return SK_OK;
}

/* ---- weight residency (docs/design/project.md, step 4) ---- */

/* the weights of h away from the device: copied to the host (SK_RESIDE_HOST), or (SK_RESIDE_DROP) only those that were not uploaded as they are from a
 * captured tensor in host memory (a mapped model file: read from it again). The tensors of every plan that point into it are remembered, and the
 * device memory is freed. On ggml-cpu the weights are in host memory already: SK_RESIDE_HOST changes nothing there. (g_mu held) */
bool rereadable(const Plan *o, int32_t pi)
{
	const DLManagedTensorVersioned *src = pi >= 0 && o && o->p && o->p->params ? o->p->params[pi] : nullptr;
	return src && !gt_of(src) && src->dl_tensor.device.device_type == kDLCPU && contiguous(src->dl_tensor);
}

/* the saved bytes of h (away) written to a file in dir and freed from host memory; false: the file could not be written (they stay) */
bool wbuf_spill(WBuf *h, const char *dir)
{
	if (!h->spill.empty() || !h->host_bytes()) return true;
	static std::atomic<uint64_t> serial{0};
	std::string path = std::string(dir && *dir ? dir : "/tmp") + "/skein-spill-" + std::to_string((long)getpid()) + "-" + std::to_string(h->id) + "-" + std::to_string(serial++) + ".bin";
	FILE *f = fopen(path.c_str(), "wb");
	if (!f) return false;
	bool ok = true;
	h->saved_len.assign(h->saved.size(), 0);
	for (size_t i = 0; i < h->saved.size() && ok; i++) {
		h->saved_len[i] = h->saved[i].size();
		if (!h->saved[i].empty()) ok = fwrite(h->saved[i].data(), 1, h->saved[i].size(), f) == h->saved[i].size();
	}
	ok = fclose(f) == 0 && ok;
	if (!ok) { unlink(path.c_str()); h->saved_len.clear(); return false; }
	h->spill = path;
	for (auto &v : h->saved) std::vector<uint8_t>().swap(v);
	return true;
}

/* (archs round 10) the pages of [at, at + n), a mapped file's, read into memory now (MADV_POPULATE_READ, Linux 5.14: the whole range; before it
 * MADV_WILLNEED). Measured on Linux 6.8: MADV_WILLNEED, posix_fadvise(WILLNEED) and readahead(2) each read 1.25 MB of a 32 MB range and no more,
 * so a background hint does not do it; reading the range in a thread of its own would outlive the mapping when the plan goes first */
void read_ahead(const uint8_t *at, size_t n)
{
	static const uintptr_t ps = (uintptr_t)sysconf(_SC_PAGESIZE);
	uintptr_t a = (uintptr_t)at & ~(ps - 1), e = ((uintptr_t)at + n + ps - 1) & ~(ps - 1);
	if (e <= a) return;
#if defined(__linux__)
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
	if (madvise((void *)a, e - a, MADV_POPULATE_READ) == 0) return;
#endif
#if defined(MADV_WILLNEED)
	madvise((void *)a, e - a, MADV_WILLNEED);
#endif
}

/* (archs round 12) read_ahead() of the ranges on a thread of its own, in chunks of 32 MB (a stop is seen between them), so that neither the compile
 * nor the first run waits for the disk: a cold 12 GB model took 23 s longer to its first token when compile read it all. A step that reaches a page
 * first reads it as before. madvise() only advises: a range unmapped meanwhile is an error it ignores, never a read of memory that is not there */
void read_ahead_async(std::shared_ptr<Prefetch> pf, std::vector<std::pair<const uint8_t *, size_t>> maps)
{
	std::thread([pf, maps = std::move(maps)] {
		auto t0 = std::chrono::steady_clock::now();
		constexpr size_t chunk = 32u << 20;
		for (auto &m : maps)
			for (size_t off = 0; off < m.second && !pf->stop; off += chunk) read_ahead(m.first + off, std::min(chunk, m.second - off));
		pf->us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
		pf->done = true;
	}).detach();
}

/* the whole pages of [at, at + n) given back to the system: a mapped file's clean pages are read from it again on use. Paged out, not discarded
 * (MADV_DONTNEED would make anonymous memory zeros): memory that is not a file's is swapped or stays, never lost */
void page_out(const uint8_t *at, size_t n)
{
#if defined(MADV_PAGEOUT) || defined(__APPLE__)
	static const uintptr_t ps = (uintptr_t)sysconf(_SC_PAGESIZE);
	uintptr_t a = ((uintptr_t)at + ps - 1) & ~(ps - 1), e = ((uintptr_t)at + n) & ~(ps - 1);
	if (e <= a) return;
#if defined(MADV_PAGEOUT)
	madvise((void *)a, e - a, MADV_PAGEOUT);
#else
	madvise((void *)a, e - a, MADV_DONTNEED);   /* (macOS: a hint, the pages keep their contents) */
#endif
#else
	(void)at; (void)n;
#endif
}

bool wbuf_evict(WBuf *h, int where, const char *spill_dir)
{
	if (where == SK_RESIDE_SPILL) {
		if (!h->where && !wbuf_evict(h, SK_RESIDE_DROP, nullptr)) return false;
		return !h->where || wbuf_spill(h, spill_dir);
	}
	if (h->in_place) {   /* (archs round 9) the mapping's pages given back; the tensors keep pointing at them */
		if (h->where || where == SK_RESIDE_HOST) return true;
		if (h->pf) h->pf->stop = true;
		for (auto &r : h->maps) page_out(r.first, r.second);
		h->where = SK_RESIDE_DROP;
		return true;
	}
	if (h->where || !h->b || (!h->owner && !h->ctx_kept)) return true;   /* (away already) */
	if (where == SK_RESIDE_HOST && devs[h->dev].cpu) return true;
	Plan *o = h->owner;
	std::vector<std::pair<const char *, size_t>> rng;   /* the tensors' memory: start, index (sorted) */
	for (size_t i = 0; i < h->tensors.size(); i++) rng.push_back({ (const char *)h->tensors[i]->data, i });
	std::sort(rng.begin(), rng.end());
	auto inside = [&](const ggml_tensor *t, size_t *ti, size_t *off) {
		if (!t->data) return false;
		const char *d = (const char *)t->data;
		auto it = std::upper_bound(rng.begin(), rng.end(), std::make_pair(d, SIZE_MAX));
		if (it == rng.begin()) return false;
		--it;
		const ggml_tensor *w = h->tensors[it->second];
		if (d >= it->first + std::max<size_t>(ggml_nbytes(w), 1) || t->buffer != w->buffer) return false;
		*ti = it->second; *off = (size_t)(d - it->first);
		return true;
	};
	std::set<const ggml_tensor *> mine(h->tensors.begin(), h->tensors.end());
	h->refs.clear();
	for (Plan *u : h->users)
		for (ggml_context *c : { u->wctx, u->gctx, u->ictx, u->lctx })
			for (ggml_tensor *t = c ? ggml_get_first_tensor(c) : nullptr; t; t = ggml_get_next_tensor(c, t)) {
				size_t ti, off;
				if (!mine.count(t) && inside(t, &ti, &off)) h->refs.push_back({ u, t, ti, off });
			}
	h->saved.assign(h->tensors.size(), {});
	for (size_t i = 0; i < h->tensors.size(); i++) {
		ggml_tensor *t = h->tensors[i];
		if (!h->readers[i] || (where == SK_RESIDE_DROP && !h->src[i].empty())) continue;   /* (one no plan reads any more: its bytes are not kept) */
		h->saved[i].resize(ggml_nbytes(t));
		ggml_backend_tensor_get(t, h->saved[i].data(), 0, ggml_nbytes(t));
	}
	for (WBuf::Ref &r : h->refs) { r.t->data = nullptr; r.t->buffer = nullptr; }
	for (ggml_tensor *t : h->tensors) { t->data = nullptr; t->buffer = nullptr; }
	{
		std::lock_guard<std::mutex> lk(wcache_mu);
		for (auto &k : h->wkeys) { auto it = wcache.find(k.first); if (it != wcache.end()) { it->second.data = nullptr; it->second.buffer = nullptr; } }
	}
	ggml_backend_buffer_free(h->b);
	h->b = nullptr;
	if (o) o->wbuf = nullptr;
	h->where = where;
	for (Plan *u : h->users) u->allocated = false;
	return true;
}

/* the weights of h on the device again, where they were made (their maker's context placed again) and every tensor that pointed into them made to
 * point into the new memory; false: no memory on the device (g_mu held) */
bool wbuf_restore(WBuf *h)
{
	if (!h->where) return true;
	if (h->in_place) { h->where = SK_RESIDE_DEVICE; return true; }   /* (read from the file again as it is used) */
	Plan *o = h->owner;
	ggml_context *wctx = o ? o->wctx : h->ctx_kept;
	ggml_backend_t wbe = o ? o->be : h->be_kept;
	if (!wctx) return false;
	/* only its own tensors are placed: the others of the context without memory (those of weight memory of other plans that is away too, views)
	 * are hidden from the allocator meanwhile (it would place them in this buffer, and a view of memory that is away cannot be made) */
	std::set<const ggml_tensor *> mine(h->tensors.begin(), h->tensors.end());
	std::vector<ggml_tensor *> hidden;
	for (ggml_tensor *t = ggml_get_first_tensor(wctx); t; t = ggml_get_next_tensor(wctx, t))
		if (!t->data && !mine.count(t)) { t->data = lazy_mark; hidden.push_back(t); }
	ggml_backend_buffer_t nb = ggml_backend_alloc_ctx_tensors(wctx, wbe);
	for (ggml_tensor *t : hidden) t->data = nullptr;
	if (!nb) return false;
	h->b = nb;
	if (o) o->wbuf = nb;
	h->bytes = ggml_backend_buffer_get_size(nb);
	FILE *sf = h->spill.empty() ? nullptr : fopen(h->spill.c_str(), "rb");
	if (!h->spill.empty() && !sf) { fprintf(stderr, "skein ggml: the spilled weights in %s cannot be read: %s\n", h->spill.c_str(), strerror(errno)); abort(); }
	{
		Upload up(h->dev);   /* (widen round 4) through pinned staging memory where the device has it */
		for (size_t i = 0; i < h->tensors.size(); i++) {
			ggml_tensor *t = h->tensors[i];
			if (sf && h->saved_len[i]) {
				std::vector<uint8_t> tmp(h->saved_len[i]);
				if (fread(tmp.data(), 1, tmp.size(), sf) != tmp.size()) { fprintf(stderr, "skein ggml: the spilled weights in %s are short\n", h->spill.c_str()); abort(); }
				up.put(t, tmp.data(), 0, ggml_nbytes(t));
				continue;
			}
			if (!h->saved[i].empty()) { up.put(t, h->saved[i].data(), 0, ggml_nbytes(t)); continue; }
			size_t off = 0;
			for (auto &part : h->src[i]) { up.put(t, part.first, off, part.second); off += part.second; }
		}
	}
	for (WBuf::Ref &r : h->refs) { r.t->data = (char *)h->tensors[r.ti]->data + r.off; r.t->buffer = h->tensors[r.ti]->buffer; }
	{
		std::lock_guard<std::mutex> lk(wcache_mu);
		for (auto &k : h->wkeys) { auto it = wcache.find(k.first); if (it != wcache.end()) { it->second.data = h->tensors[k.second]->data; it->second.buffer = h->tensors[k.second]->buffer; } }
	}
	if (sf) { fclose(sf); unlink(h->spill.c_str()); h->spill.clear(); h->saved_len.clear(); }
	h->refs.clear();
	h->saved.clear();
	h->where = SK_RESIDE_DEVICE;
	for (Plan *u : h->users) u->allocated = false;
	return true;
}

/* a plan goes: the weight memory it reads forgets it. Memory it made that other plans still read keeps its weight context (the tensors of that
 * memory: placed again when it comes back), so it can still move; nothing is brought back here (at the end of a process the captured tensors a
 * dropped weight is read from may be gone already) */
void plan_gone(Plan *pl)
{
	std::lock_guard<std::recursive_mutex> lk(g_mu);
	bool kept = false;
	/* (compiler round 19) the tensors it was the last reader of: nothing holds their captured tensors any more, so nothing may find or read them */
	std::set<WBuf *> lost;
	for (auto &v : pl->vouch) if (v.second < v.first->readers.size() && v.first->readers[v.second] && !--v.first->readers[v.second]) {
		WBuf *h = v.first;
		if (v.second < h->src.size()) h->src[v.second].clear();
		if (v.second < h->saved.size()) std::vector<uint8_t>().swap(h->saved[v.second]);
		lost.insert(h);
	}
	pl->vouch.clear();
	for (WBuf *h : lost) {
		std::lock_guard<std::mutex> wl(wcache_mu);
		for (auto k = h->wkeys.begin(); k != h->wkeys.end();) {
			if (h->readers[k->second]) { ++k; continue; }
			auto it = wcache.find(k->first);
			if (it != wcache.end() && it->second.owner.lock().get() == h) wcache.erase(it);
			k = h->wkeys.erase(k);
		}
	}
	for (auto &h : pl->held) {
		h->users.erase(pl);
		h->refs.erase(std::remove_if(h->refs.begin(), h->refs.end(), [pl](const WBuf::Ref &r) { return r.pl == pl; }), h->refs.end());
		if (h->owner != pl) continue;
		h->owner = nullptr;
		if (h->in_place) { h->tensors.clear(); continue; }   /* (its memory is the file's: nothing to place again) */
		if (!h->users.empty() && pl->wctx) { h->ctx_kept = pl->wctx; h->be_kept = pl->be; kept = true; continue; }
		h->tensors.clear();
		h->param_of.clear();
		h->saved.clear();
		h->src.clear();
		h->readers.clear();
	}
	if (kept) pl->wctx = nullptr;   /* (now the memory's) */
}

/* (ternary round 9) the bytes of weight buffer h that plan pl is charged: all of it when it made it, else the bytes of the tensors it reads there */
uint64_t plan_share(const Plan *pl, const WBuf *h)
{
	auto it = pl->reads.find(h->id);
	return it == pl->reads.end() ? h->bytes : std::min<uint64_t>(it->second, h->bytes);
}

sk_status g_plan_memory_kinds(void *, void *plan, sk_plan_memory *out)
{
	Plan *pl = (Plan *)plan;
	/* (without g_mu: a project asks before each run, and a running plan holds g_mu for the whole run; what it reads is set at compile, residency
	 * aside, which is atomic) */
	thread_local std::vector<uint64_t> ids, bytes, drop, host;   /* (valid until this thread's next call) */
	uint64_t w = 0;
	if (pl->wctx) for (ggml_tensor *t = ggml_get_first_tensor(pl->wctx); t; t = ggml_get_next_tensor(pl->wctx, t)) if (t->data != lazy_mark && !pl->pinned_w.count(t)) w += ggml_nbytes(t);   /* (cleanup 10: a weight read in the owner's tensor is the owner's) */
	out->device = devs[pl->dev].name.c_str();
	out->weights = w;
	out->working = plan_need(pl) - w;
	ids.clear(); bytes.clear(); drop.clear(); host.clear();
	out->resident = true;
	std::set<uint64_t> seen;
	for (auto &h : pl->held) {
		if (!seen.insert(h->id).second) continue;
		/* (ternary round 9) another plan's buffer: the bytes of its tensors this plan reads (its own: all of it) */
		uint64_t b = plan_share(pl, h.get());
		ids.push_back(h->id);
		bytes.push_back(b);
		/* (backlog sprint) of another plan's buffer, the part of its share that is read again from captured tensors: the buffer's droppable bytes
		 * may be other tensors than the ones it reads. min(droppable, share) had a share of transformed weights read again from their files, and
		 * an eviction under a host budget dropped a model whose transformed weights then stayed in host memory instead of the spill directory */
		auto rd = pl->reads.count(h->id) ? pl->reads_drop.find(h->id) : pl->reads_drop.end();
		drop.push_back(pl->reads.count(h->id) ? std::min<uint64_t>(rd == pl->reads_drop.end() ? 0 : rd->second, b) : std::min<uint64_t>(h->droppable, b));
		host.push_back(h->where ? std::min<uint64_t>(h->host_bytes(), b) : 0);   /* (racy while it moves: an estimate) */
		if (h->where) out->resident = false;
	}
	out->weight_ids = ids.data();
	out->weight_bytes = bytes.data();
	out->nweights = ids.size();
	if (out->struct_size >= offsetof(sk_plan_memory, weight_host) + sizeof out->weight_host) { out->weight_droppable = drop.data(); out->weight_host = host.data(); }
	if (out->struct_size >= offsetof(sk_plan_memory, fixed) + sizeof out->fixed) { out->temporaries = plan_temps(pl); out->fixed = devs[pl->dev].fixed; }   /* (cleanup 3) */
	return SK_OK;
}

/* (cleanup 4) sk_backend.device_memory: what is free on a device now (when asked: dev_free()), and the
 * device's temporaries and fixed part as plan_memory_kinds() reports them (ggml-cuda measured, the others not known; ggml-cpu's fixed part none) */
sk_status g_device_memory(void *, const char *device, uint64_t *free_now, uint64_t *temporaries, uint64_t *fixed)
{
	if (free_now) *free_now = 0;
	*temporaries = *fixed = SK_MEMORY_UNKNOWN;
	for (size_t i = 0; i < devs.size(); i++) {
		if (!device || devs[i].name != device) continue;
		if (free_now) *free_now = dev_free((int)i);
		if (devs[i].cuda) *temporaries = dev_temps((int)i);
		*fixed = devs[i].cpu ? 0 : devs[i].fixed;
		return SK_OK;
	}
	return fail(SK_E_DEVICE, "ggml: no device '%s'", device ? device : "");
}

/* (archs round 10) sk_backend.weight_as_is: ggml-cpu multiplies a block type as it is where cpu_dot_q8() says so (its products of a Q8_1
 * activation; the others are dequantised to Float32 when the plan is made), the GPUs every block type they have a product for */
int32_t g_weight_as_is(void *, const char *device, int32_t dtype, const sk_program *p)
{
	int d = device ? dev_by_name(device) : -1;
	ggml_type t = SK_DTYPE_IS_QUANT(dtype) ? gtype(dtype) : GGML_TYPE_COUNT;
	if (d < 0 || t == GGML_TYPE_COUNT || !ggml_is_quantized(t)) return -1;
	if (devs[d].cpu) return cpu_dot_q8(t, p) ? 1 : 0;
	return 1;
}

sk_status g_plan_reside(void *, void *plan, int where, const char *spill_dir)
{
	Plan *pl = (Plan *)plan;
	DevLock dl(pl->dev);
	std::lock_guard<std::recursive_mutex> lk(g_mu);
	for (auto &h : pl->held) {
		if (where == SK_RESIDE_DEVICE) { if (h->where && !wbuf_restore(h.get())) return oom(pl, "its weights (brought back to the device)"); }
		/* (ternary round 9) another plan's buffer, of which it reads less than half, stays while any other plan reads it: moving it off frees
		 * memory this plan is not charged, and makes its plans bring it back */
		else if (plan_share(pl, h.get()) * 2 < h->bytes && std::any_of(h->users.begin(), h->users.end(), [pl](Plan *u) { return u != pl; })) continue;
		else if (!wbuf_evict(h.get(), where, spill_dir)) return fail(SK_E_IO, "ggml: the weights could not be written to the spill directory %s", spill_dir ? spill_dir : "");
	}
	return SK_OK;
}
/* (memory limits are guidance) the device's graph buffer given back between runs: made again, as when the plans on the device lay out again (the next run
 * of any plan on it allocates the buffer it needs) */
sk_status g_release_working(void *, void *plan)
{
	Plan *pl = (Plan *)plan;
	DevLock dl(pl->dev);
	std::lock_guard<std::recursive_mutex> lk(g_mu);
	if (!pl->alloc || !pl->alloc->ga) return SK_OK;
	ggml_gallocr_free(pl->alloc->ga);
	pl->alloc->ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(pl->be));
	pl->alloc->last = nullptr;
	return SK_OK;
}
/* the graph's values live in the device's one graph buffer, which each plan on the device uses in turn (SharedAlloc) */
sk_status g_plan_memory_shared(void *, void *plan, uint64_t *bytes) { *bytes = plan_values((Plan *)plan); return SK_OK; }

/* a plan that did not fit its device: out of memory, with what it needs (and `more` it would grow its device's temporaries by) as the error's detail ({"needs": bytes}: placement plans again with it) */
sk_status oom(const Plan *pl, const char *what, uint64_t more)
{
	char msg[300], detail[80];
	uint64_t need = plan_need(pl) + more;
	/* (cleanup, Q2) the graph's values (one allocation of compute_bytes) refused while the driver says that much is free: the difference is memory the
	 * driver counts and does not hand out; free_now says less from now on, and the sizing re-sizes once */
	if (!strcmp(what, "the graph's values") && pl->compute_bytes) {
		const uint64_t fr = dev_free_raw(pl->dev);
		if (getenv("SKEIN_GGML_TRACE")) fprintf(stderr, "ggml plugin: the graph's values of %.1f MiB were refused with %.1f MiB free on %s (reserve %.1f MiB)\n", pl->compute_bytes / 1048576.0, fr / 1048576.0, devs[pl->dev].name.c_str(), devs[pl->dev].reserve / 1048576.0);
		if (fr >= pl->compute_bytes) devs[pl->dev].reserve = std::max<uint64_t>(devs[pl->dev].reserve, fr - pl->compute_bytes);
	}
	snprintf(msg, sizeof msg, "ggml: no memory on %s for %s (the program needs %.2f GB there, of which the values its graph computes take %.2f GB)", devs[pl->dev].name.c_str(), what,
		need / 1073741824.0, pl->compute_bytes / 1073741824.0);
	snprintf(detail, sizeof detail, "{\"needs\":%llu}", (unsigned long long)need);
	if (getenv("SKEIN_GGML_TRACE")) fprintf(stderr, "ggml plugin: %s\n", msg);
	host->fail_detail(SK_E_OUT_OF_MEMORY, msg, detail);
	return SK_E_OUT_OF_MEMORY;
}

/* a plan whose operations' temporaries do not fit: the figures compared (what they grow the device's by, over the largest bound of a plan let
 * compile there, and what the device has free) in the message and the detail. Before, oom()'s message gave the plan's weights and values as
 * what it needs for its temporaries ("the program needs 0.59 GB": Qwen3-0.6B's weights), and nothing of the temporaries */
sk_status oom_temps(const Plan *pl, uint64_t more, uint64_t free)
{
	char msg[400], detail[200], b[4][24];
	const uint64_t need = plan_need(pl), v[4] = { more, pl->temp_bytes, free, need };
	for (int i = 0; i < 4; i++)
		if (v[i] >= (1ull << 30)) snprintf(b[i], sizeof b[i], "%.2f GB", v[i] / 1073741824.0);
		else snprintf(b[i], sizeof b[i], "%.0f MB", v[i] / 1048576.0);
	snprintf(msg, sizeof msg, "ggml: no memory on %s for its operations' temporaries: they would grow the device's by %s (%s at most for this program), "
		"%s is free (the program's weights and values take %s there besides)", devs[pl->dev].name.c_str(), b[0], b[1], b[2], b[3]);
	snprintf(detail, sizeof detail, "{\"needs\":%llu,\"temporaries\":%llu,\"temporaries_growth\":%llu,\"free\":%llu}", (unsigned long long)(need + more),   /* (what placement plans again with: the program and the growth) */
		(unsigned long long)pl->temp_bytes, (unsigned long long)more, (unsigned long long)free);
	if (getenv("SKEIN_GGML_TRACE")) fprintf(stderr, "ggml plugin: %s\n", msg);
	host->fail_detail(SK_E_OUT_OF_MEMORY, msg, detail);
	return SK_E_OUT_OF_MEMORY;
}

void g_shutdown(void *)
{
	{
		std::lock_guard<std::mutex> lk(ups_mu);
		for (auto &e : ups) {
			Uploader *u = e.second.get();
			std::lock_guard<std::mutex> ul(u->mu);
			if (!u->ok) continue;
			if (u->be) ggml_backend_synchronize(u->be);
			for (int k = 0; k < Uploader::SLOTS; k++) if (u->ev[k]) { ggml_backend_event_free(u->ev[k]); u->ev[k] = nullptr; }
			if (u->buf) { ggml_backend_buffer_free(u->buf); u->buf = nullptr; u->base = nullptr; }
			if (u->be) { ggml_backend_free(u->be); u->be = nullptr; }
			u->ok = false;
		}
	}
	{
		std::lock_guard<std::mutex> lk(gt_mu);
		for (auto &e : pool) ggml_backend_buffer_free(e.second);
		pool.clear(); pooled = 0;
	}
#ifdef SKEIN_GGML_CUDA_KERNELS
	skein_vision_shutdown();   /* (its scratch buffers and cuBLAS handles, while the devices' contexts are there) */
#endif
	for (Dev &d : devs) if (d.be) { ggml_backend_free(d.be); d.be = nullptr; }
}

/* the physical id of the card (the device UUID as 32 hex digits, so that every plugin names a card alike) from ggml's PCI bus id, through NVML;
 * the bus id where NVML has no such card */
void *nvml_lib()
{
	typedef int (*init_fn)(void);
	static void *nvml = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
	static bool ok = nvml && dlsym(nvml, "nvmlInit_v2") && ((init_fn)dlsym(nvml, "nvmlInit_v2"))() == 0;
	return ok ? nvml : nullptr;
}

/* (cleanup 3) NVML's handle of the card at PCI bus id pci; NULL where NVML has none */
void *nvml_dev(const char *pci)
{
	typedef int (*by_pci_fn)(const char *, void **);
	void *nvml = nvml_lib(), *h = nullptr;
	by_pci_fn by_pci = nvml ? (by_pci_fn)dlsym(nvml, "nvmlDeviceGetHandleByPciBusId_v2") : nullptr;
	return by_pci && by_pci(pci, &h) == 0 ? h : nullptr;
}

/* (cleanup 3) what this process holds on device d as the driver counts it (NVML: its CUDA context, every buffer, ggml-cuda's pools, libraries'
 * workspaces); UINT64_MAX where it cannot be read (no NVML, a card NVML has not, a process it does not list or counts no memory of: another pid
 * namespace, WDDM). About 60 us a read (RTX 3090): read around a plan's first runs only (temp_watch()) */
uint64_t proc_used(int d)
{
	struct Info { unsigned int pid; unsigned long long used; unsigned int gpu_instance, compute_instance; };   /* (nvmlProcessInfo_t, v2 and v3 alike) */
	typedef int (*procs_fn)(void *, unsigned int *, Info *);
	static procs_fn procs = [] {
		void *nvml = nvml_lib();
		procs_fn f = nvml ? (procs_fn)dlsym(nvml, "nvmlDeviceGetComputeRunningProcesses_v3") : nullptr;
		return f ? f : nvml ? (procs_fn)dlsym(nvml, "nvmlDeviceGetComputeRunningProcesses_v2") : nullptr;
	}();
	if (!procs || d < 0 || (size_t)d >= devs.size() || !devs[d].nvml) return UINT64_MAX;
	thread_local std::vector<Info> v(64);
	const unsigned int me = (unsigned int)getpid();
	for (int tries = 0; tries < 4; tries++) {
		unsigned int n = (unsigned int)v.size();
		const int r = procs(devs[d].nvml, &n, v.data());
		if (r == 7) { v.resize(n + 16); continue; }   /* (NVML_ERROR_INSUFFICIENT_SIZE: n is the count now) */
		if (r != 0) return UINT64_MAX;
		for (unsigned int i = 0; i < n; i++) if (v[i].pid == me) return v[i].used == ~0ULL ? UINT64_MAX : (uint64_t)v[i].used;
		return UINT64_MAX;
	}
	return UINT64_MAX;
}

/* (cleanup 4) what is free on device d now: NVML's count for a card it has (about 7 us), else ggml's (ggml-cuda: cudaMemGetInfo, about 1 ms once the
 * context has run work: it waits for the device; 7 us idle, RTX 3090). The room of every run's plan reads it: grad_fd.phpt's 12919 plans took
 * 14 s longer through cudaMemGetInfo. 0: not known (a unified device: its memory is the host's) */
/* (compiler 4) a card's memory by NVML (h: nvml_dev()): false where NVML does not say. The total is what a CUDA context can use, cudaMemGetInfo's:
 * NVML's total less what the driver reserves (nvmlDeviceGetMemoryInfo_v2; the first version's total has it: 24576 MiB on the 3090 for CUDA's
 * 24116, another device profile key). Without the second version, false (ggml's figures, through the context) */
bool nvml_memory(void *h, size_t *free, size_t *total)
{
	struct Mem2 { unsigned int version; unsigned long long total, reserved, free, used; };   /* (nvmlMemory_v2_t) */
	typedef int (*mem_fn)(void *, Mem2 *);
	static mem_fn mem = [] { void *nvml = nvml_lib(); return nvml ? (mem_fn)dlsym(nvml, "nvmlDeviceGetMemoryInfo_v2") : nullptr; }();
	Mem2 m = {};
	m.version = (unsigned int)sizeof(Mem2) | (2u << 24);   /* (nvmlMemory_v2: NVML_STRUCT_VERSION(Memory, 2)) */
	if (!mem || !h || mem(h, &m) != 0 || m.reserved > m.total) return false;
	*free = (size_t)m.free; *total = (size_t)(m.total - m.reserved);
	return true;
}

uint64_t dev_free_raw(int d)
{
	struct Mem { unsigned long long total, free, used; };   /* (nvmlMemory_t) */
	typedef int (*mem_fn)(void *, Mem *);
	static mem_fn mem = [] { void *nvml = nvml_lib(); return nvml ? (mem_fn)dlsym(nvml, "nvmlDeviceGetMemoryInfo") : nullptr; }();
	if (d < 0 || (size_t)d >= devs.size() || !devs[d].dev || devs[d].unified) return 0;
	Mem m;
	if (mem && devs[d].nvml && mem(devs[d].nvml, &m) == 0) return (uint64_t)m.free;
	size_t fr = 0, tot = 0;
	ggml_backend_dev_memory(devs[d].dev, &fr, &tot);
	return fr;
}

uint64_t dev_free(int d)
{
	const uint64_t fr = dev_free_raw(d);
	if (d < 0 || (size_t)d >= devs.size()) return fr;
	return fr > devs[d].reserve ? fr - devs[d].reserve : 1;   /* (0 would say "not known") */
}

std::string phys_of(const char *pci)
{
	typedef int (*by_pci_fn)(const char *, void **);
	typedef int (*uuid_fn)(void *, char *, unsigned int);
	void *nvml = nvml_lib(), *h = nullptr;
	char u[96] = "";
	if (!nvml) return pci;
	by_pci_fn by_pci = (by_pci_fn)dlsym(nvml, "nvmlDeviceGetHandleByPciBusId_v2");
	uuid_fn get_uuid = (uuid_fn)dlsym(nvml, "nvmlDeviceGetUUID");
	if (!by_pci || !get_uuid || by_pci(pci, &h) != 0 || get_uuid(h, u, sizeof u) != 0) return pci;
	std::string hex;   /* "GPU-e9f18e89-3877-..." -> "e9f18e89387..." */
	for (const char *c = strncmp(u, "GPU-", 4) ? u : u + 4; *c; c++) if (*c != '-') hex += *c;
	return hex;
}

} // namespace

static sk_status plugin_init(const sk_host_api *h, sk_register_backend_fn reg)
{
	host = h;
	par_for_threads = host_threads;
	if (h->abi_version != SKEIN_PLUGIN_ABI_VERSION) return SK_E_UNSUPPORTED;
	setenv("GGML_VK_DISABLE_MMVQ", "1", 0);
#ifdef SKEIN_GGML_CUDA_KERNELS
	{   /* (round 88) SKEIN_GGML_RUN_GRAPHS=1: a run of a ggml-cuda plan as one CUDA graph (run_graph.cu); ggml's own graphs, one a part, off: they cannot
		 * be captured inside it, and ggml reads its switch once, process-wide. Unset: ggml's own graphs, and (round 91) a plan with own nodes captured
		 * whole by itself (option run_graph); 0: no plan captured whole */
		const char *rg = getenv("SKEIN_GGML_RUN_GRAPHS");
		g_run_graphs = rg && *rg && strcmp(rg, "0") != 0;
		g_no_run_graphs = rg && strcmp(rg, "0") == 0;
		if (g_run_graphs) setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
	}
#endif
	/* an abort in ggml (a GGML_ASSERT) prints its message and ends the process at once: ggml's default forks gdb to print a backtrace, which can
	 * hang for minutes (round 53: 8 minutes, a get_rows out of range on ggml-cpu); GGML_BACKTRACE=1 keeps ggml's. Also for ggml's std::terminate
	 * handler (GGML_NO_BACKTRACE) */
	if (!getenv("GGML_BACKTRACE")) {
		setenv("GGML_NO_BACKTRACE", "1", 0);
		ggml_set_abort_callback([](const char *message) { if (tl_translating || (tl_running && tl_cuda_oom)) throw GgmlRefused(message); fprintf(stderr, "ggml: %s\n", message); fflush(stderr); });
	}
	ggml_log_set([](ggml_log_level level, const char *text, void *) {
		if (level < GGML_LOG_LEVEL_WARN) return;
		/* (memory round) a failed allocation is reported by the plugin (DoesNotFitException) or recovered from (the program placed again): ggml's own lines about it are for SKEIN_GGML_TRACE */
		if (strstr(text, "CUDA error: out of memory")) tl_cuda_oom = true;
		if ((strstr(text, "cudaMalloc failed") || strstr(text, "failed to allocate") || (tl_running && tl_cuda_oom)) && !getenv("SKEIN_GGML_TRACE")) return;
		fputs(text, stderr);
	}, nullptr);   /* ggml's chatter off */   /* products with quantised weights in floating point: the activation is not quantised */
	/* SKEIN_GGML_RPC=host:port[,host:port...]: the devices of those ggml-rpc servers (ggml-rpc-server) as devices "ggml-rpc:N", when ggml was
	 * built with GGML_RPC. A remote device is taken to multiply in floating point (its activation not quantised) with Metal's limits, the
	 * conservative choice: ggml-rpc does not say what the server runs, nor ask it whether it supports an operation */
	if (const char *eps = getenv("SKEIN_GGML_RPC")) {
		ggml_backend_reg_t rr = ggml_backend_reg_by_name("RPC");
		typedef ggml_backend_reg_t (*add_fn)(const char *);
		add_fn add = rr ? (add_fn)ggml_backend_reg_get_proc_address(rr, "ggml_backend_rpc_add_server") : nullptr;
		if (!add) fprintf(stderr, "ggml plugin: SKEIN_GGML_RPC is set, but this ggml has no RPC backend (GGML_RPC=ON)\n");
		for (std::string rest = eps; add && !rest.empty();) {
			size_t c = rest.find(',');
			std::string ep = rest.substr(0, c);
			rest = c == std::string::npos ? "" : rest.substr(c + 1);
			ggml_backend_reg_t r = ep.empty() ? nullptr : add(ep.c_str());
			if (!r) { if (!ep.empty()) fprintf(stderr, "ggml plugin: no ggml-rpc server at %s\n", ep.c_str()); continue; }
			for (size_t k = 0; k < ggml_backend_reg_dev_count(r); k++) ggml_backend_device_register(ggml_backend_reg_dev_get(r, k));
		}
	}
	for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
		ggml_backend_dev_t d = ggml_backend_dev_get(i);
		enum ggml_backend_dev_type ty = ggml_backend_dev_type(d);
		if (ty != GGML_BACKEND_DEVICE_TYPE_GPU && ty != GGML_BACKEND_DEVICE_TYPE_CPU) continue;
		/* (compiler 4) A Vulkan device starts at its first use (backend_of()): ggml-vulkan creates its VkDevice at the first buffer-type query, which
		 * fails, and throws, when the GPU or the process is short of memory (vk::InitializationFailedError: uncaught, it aborted the process at load,
		 * control.phpt under the ggml suite's load). It is listed from its physical device alone; one that does not start is unavailable then. The
		 * others' buffer types are queried here (no context of their own); dev_list stays in devs' order */
		/* (the rest of its start too: a std::bad_alloc in a device's memory query, its properties or the measure of its fixed part, under a
		 * process short of memory, ended the process as uncaught at load, device_start_fails.phpt. The device is left out, as one whose start failed) */
		const size_t had = devs.size();
		try {
			if (ty == GGML_BACKEND_DEVICE_TYPE_CPU || strncmp(ggml_backend_dev_name(d), "Vulkan", 6)) (void)ggml_backend_dev_buffer_type(d);   /* (ggml-vulkan's makes its VkDevice: at the device's first use, backend_of()) */
			Dev x;
			std::string n = ggml_backend_dev_name(d), kind = ty == GGML_BACKEND_DEVICE_TYPE_CPU ? "cpu" : n.rfind("Vulkan", 0) == 0 ? "vulkan" : n.rfind("CUDA", 0) == 0 ? "cuda"
				: n.rfind("ROCm", 0) == 0 || n.rfind("HIP", 0) == 0 ? "hip" : n.rfind("MTL", 0) == 0 || n.rfind("Metal", 0) == 0 ? "metal" : n.rfind("RPC", 0) == 0 ? "rpc" : "gpu";
			int idx = 0;
			for (char c : n) if (c >= '0' && c <= '9') idx = idx * 10 + (c - '0');
			x.dev = d;
			x.float_qmm = kind == "vulkan" || kind == "metal" || kind == "rpc";
			x.cpu = kind == "cpu";
			x.cuda = kind == "cuda";
			x.vulkan = kind == "vulkan";
			x.metal = kind == "metal" || kind == "rpc";
			x.unified = x.cpu || kind == "metal";
			x.precision = x.cpu ? SK_PRECISION_HIGHEST : 0;   /* (a GPU's: product_class(), when it is first planned for) */
			x.name = "ggml-" + kind + ":" + std::to_string(idx);
			/* (compiler 4) a card's name and memory without its CUDA context: ggml-cuda's memory query and props (cudaMemGetInfo) make it, 300 MB
			 * held on every card by a process whose graphs all run on the CPU (SkeinApp: 719 MiB on the 3090). NVML reads the card by its PCI bus
			 * id; the context is made with the device's backend (backend_of()), as PyTorch makes it at the device's first use. Without NVML, ggml's */
			size_t fr = 0, tot = 0;
			char pci[32] = "";
			const bool quiet = x.cuda && !skein_cuda_pci(idx, pci, sizeof pci) && (x.nvml = nvml_dev(pci)) && nvml_memory(x.nvml, &fr, &tot);
			const char *device_id = pci[0] ? pci : nullptr;
			if (!quiet) {
				ggml_backend_dev_memory(d, &fr, &tot);
				ggml_backend_dev_props props;
				ggml_backend_dev_get_props(d, &props);
				device_id = props.device_id;
				if (x.cuda && props.device_id) x.nvml = nvml_dev(props.device_id);
			}
			x.total = tot;
			x.free = fr;
			x.phys = x.unified ? "host" : device_id ? phys_of(device_id) : x.name;   /* (one memory: the planner counts it once) */
			if (kind == "rpc") x.phys = std::string("rpc://") + (ggml_backend_dev_description(d) ? ggml_backend_dev_description(d) : "") + "#" + std::to_string(idx);   /* (its server: SKEIN_DEVICES names it rpc://host:port) */
			devs.push_back(x);
			/* (cleanup 4) ggml-cuda's fixed part: measured when the device's backend is made (backend_of(), at its first plan: compile_front());
			 * not known before (0), as on the other GPUs */
		}
		catch (const std::exception &e) { devs.resize(had); fprintf(stderr, "ggml plugin: %s did not start (%s); it is left out\n", ggml_backend_dev_name(d), e.what()); continue; }
		catch (...) { devs.resize(had); fprintf(stderr, "ggml plugin: %s did not start; it is left out\n", ggml_backend_dev_name(d)); continue; }
	}
	/* ggml's registry unloads its backend libraries at exit, under the threads that the GPU drivers keep running: the process then crashes on the
	 * way out. Pin them (and the drivers) for the life of the process. */
#ifdef __linux__
	dl_iterate_phdr([](dl_phdr_info *info, size_t, void *) -> int {
		const char *n = info->dlpi_name;
		if (n && *n && (strstr(n, "libggml") || strstr(n, "libvulkan") || strstr(n, "nvidia") || strstr(n, "libcuda"))) dlopen(n, RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE);
		return 0;
	}, nullptr);
#else   /* (elsewhere libggml itself, which holds the registry; Metal keeps no driver threads of its own) */
	Dl_info li;
	if (dladdr((void *)ggml_backend_dev_count, &li) && li.dli_fname) dlopen(li.dli_fname, RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE);
#endif
	for (size_t i = 0; i < devs.size(); i++) {
		sk_backend_device bd{};
		bd.struct_size = sizeof bd;
		bd.kind = devs[i].cpu ? SK_DEVICE_KIND_CPU : SK_DEVICE_KIND_GPU;
		bd.free_memory = devs[i].free;
		bd.name = devs[i].name.c_str();
		bd.physical_id = devs[i].phys.c_str();
		bd.dlpack_device_type = kDLExtDev;
		bd.dlpack_device_id = DEV_BASE + (int)i;
		bd.memory_bytes = devs[i].total;
		bd.value_alignment = devs[i].dev && !devs[i].vulkan ? (uint32_t)ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(devs[i].dev)) : 0;   /* (Vulkan: when it starts) */   /* (widen round 12: the graph allocator rounds each value up to it) */
		bd.max_value_elements = 2147483647ull;   /* (issue #27: too_many() below refuses a value of 2^31 elements or more) */
		bd.host_accessible = devs[i].unified;   /* (for the planner: no link cost to the host; the tensors are still the plugin's, kDLExtDev) */
		bd.flags = (devs[i].float_qmm ? 0 : SK_DEVICE_Q8_1_PRODUCTS) | SK_DEVICE_HOLDS_64BIT_AS_32;   /* (ggml-cuda, ggml-cpu: MMVQ/MMQ, vec_dot) */
#ifdef SKEIN_GGML_CUDA_KERNELS
		if (devs[i].cuda && !devs[i].unified) bd.flags |= SK_DEVICE_MAPPED_LOOKUPS;
#endif
		if (devs[i].cuda) bd.flags |= SK_DEVICE_DEFERRED_RUNS;   /* (cleanup 8c: run_plan()'s defer, ggml-cuda only: one stream, its events) */
		if (!devs[i].cpu) bd.flags |= SK_DEVICE_EMULATED_F32_PRODUCTS;   /* (a GPU's Float32 products are TF32 or Float16-staged: 'high' and 'highest' are
		                                                                   * mul_mat_exact()'s or mul_mat_rows()'s, product_class(); measured lazily, so every GPU says so) */
		dev_list.push_back(bd);
	}
	sk_backend b;
	memset(&b, 0, sizeof b);
	b.struct_size = sizeof b;
	b.name = "ggml";
	static const char *const option_keys[] = { "add_delay_us", "add_norm", "attention_grad_kernel", "attention_kernel", "attention_length", "attn_decode", "awq_kernel", "awq_mmq_from", "awq_mv_rows", "batch_norm_kernel", "conv2d_grad_kernel", "conv2d_kernel", "conv_slots", "cross_entropy_kernel", "device", "exact_tanh", "f16_gemm_rows", "f16_sums", "gdn_slots", "graph_budget", "graph_test", "group_norm_kernel", "host_results", "in_place", "linear_kernel", "mmq_from", "mv16", "pass_delay_us", "pool_test", "q2s_rows", "q4k_mma", "q4k_mma_rows", "q4k_mma_sums", "q8k_direct", "quant_head", "quant_head_sigmas", "run_graph", "temp_test", "threads", "upsample_kernel", NULL };   /* (what compile() reads: a project's other keys are an error) */
	b.option_keys = option_keys;
	b.priority = 1;
	b.flags = SK_BACKEND_STATIC_SHAPES | SK_BACKEND_CONST_PARAMS | SK_BACKEND_BOUNDED_SHAPES;   /* (compiler round 4: bounded programs once, at the bound) */
	b.devices = g_devices;
	b.supports = g_supports;
	b.compile = g_compile;
	b.compile_begin = g_compile_begin;
	b.transfer_revision = 2;   /* (2: compiler round 11, a device tensor is read to the host through the pinned slots: staged_get()) */
	b.device_memory = g_device_memory;
	b.compile_finish = g_compile_finish;
	b.free_plan = g_free;
	b.run = g_run;
	b.run_async = g_run_async;
	b.run_deferred = g_run_deferred;
	b.ready = g_ready;
	b.tensor_ready = g_tensor_ready;
	b.transfer = g_transfer;
	b.copy = g_copy;
	b.shutdown = g_shutdown;
	b.plan_memory = g_plan_memory;
	b.plan_memory_shared = g_plan_memory_shared;
	b.release_working = g_release_working;
	b.step_workspace = g_step_workspace;
	b.plan_memory_kinds = g_plan_memory_kinds;
	b.weight_as_is = g_weight_as_is;
	b.plan_reside = g_plan_reside;
	b.tensor_reside = g_tensor_reside;
	b.claims = g_claims; b.runs_kernels = g_runs_kernels; b.own_steps = g_own_steps; b.compute_dtypes = g_compute_dtypes;
	b.units = g_units;
	b.plan_info = g_plan_info;
	return reg(&b);
}

/* No C++ exception leaves the plugin through its C entry: one that escapes plugin_init (a std::bad_alloc under a process short of memory) is
 * the init's failure, which the host reports, and the process goes on without the plugin's devices */
extern "C" __attribute__((visibility("default"))) sk_status skein_plugin_init(const sk_host_api *h, sk_register_backend_fn reg)
{
	try { return plugin_init(h, reg); }
	catch (const std::bad_alloc &) { return fail(SK_E_OUT_OF_MEMORY, "ggml plugin: out of memory while it started"); }
	catch (const std::exception &e) { return fail(SK_E_BACKEND, "ggml plugin: its start failed: %s", e.what()); }
	catch (...) { return fail(SK_E_BACKEND, "ggml plugin: its start failed"); }
}
