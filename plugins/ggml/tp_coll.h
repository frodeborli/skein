// SPDX-License-Identifier: MIT OR Apache-2.0
// Tensor parallelism's device collectives (tp round 3): the all-reduce and all-gather of a group of devices, through host memory that every device
// of the group maps (pinned, when the plugin has its CUDA kernels). The node "skein.tp_collective" (libskein's partitioner, core/src/tp.cpp).
//
// The protocol, one for every kind of device (tp_coll.cu on ggml-cuda, tp_coll.cpp on ggml-cpu): a collective runs as TP_NB blocks; a payload goes
// in rounds of at most TP_NB x TP_CB floats, block b taking floats [b TP_CB, (b + 1) TP_CB) of each round. Every device counts its rounds per block
// (the same count on every device: they run the same collectives in the same order, each the same number of rounds); round r of block b on rank q:
//   - q writes its floats of the round into its region of the staging for block b and parity r & 1, then (after a system-wide fence) sets
//     flag[q][b] = r;
//   - q waits until flag[p][b] >= r for every rank p (bounded: past the timeout, or once another rank failed, it sets the group's error and stops);
//   - q reads every rank's region (rank 0 first: the sum in device order, in Float32) and writes its result.
// The staging of a block is two regions per rank (by parity): a rank writes round r + 2 only after every rank set its flag of round r + 1, which a
// rank does after it read round r. A rank that never arrives leaves the others' flags unmet: each stops at its timeout; no device waits for ever.
#pragma once
#include <atomic>
#include <cstdint>
#include <cstddef>

constexpr int TP_NB = 8;                  /* blocks of a collective */
constexpr int64_t TP_CB = 1 << 17;        /* floats of a block's round (512 KB) */
constexpr int TP_MAX = 16;                /* devices of a group */

struct TpErr {
	volatile int32_t code;                /* 0: none; 1: a rank waited past its timeout; 2: a rank failed on its own (missing) */
	volatile int32_t waiting, missing, point;
	volatile int64_t round, ms;
};

/* the group's host memory: the error, the flags [k][TP_NB], the staging [2][k][TP_NB][TP_CB] */
struct TpGroup {
	int64_t id = 0;
	int k = 0;
	void *base = nullptr;
	bool pinned = false;
	TpErr *err = nullptr;
	volatile int64_t *flags = nullptr;
	float *staging = nullptr;
	int64_t host_rounds[TP_MAX][TP_NB] = {};   /* a CPU rank's counters (a GPU rank's: in its device's memory, tp_coll.cu) */
	std::atomic<int64_t> arrived[TP_MAX] = {};   /* per rank: the collectives its host has reached (launched, or part of a CUDA graph it launched): tp_arrive() */
	float *stage(int par, int rank, int b) const { return staging + (((size_t)par * k + rank) * TP_NB + b) * TP_CB; }
};

/* one collective node of a plan (its own operation's userdata) */
struct TpColl {
	int64_t id = 0;
	int rank = 0, k = 0, kind = 0;        /* kind 0: all-reduce (the sum), 1: all-gather */
	int gaxis = 0;                        /* all-gather: the axis in ggml's order */
	int point = 0;
	int64_t sizes[TP_MAX] = {};           /* all-gather: each rank's block along the axis */
	int64_t timeout_ms = 60000;
};

/* the shape of a collective's payload: n floats (all-reduce); outer rows of each rank's block of sizes[q] x inner floats (all-gather) */
struct TpShape {
	int64_t n = 0, outer = 1, inner = 1, total = 0;
	int64_t off[TP_MAX] = {};
};

TpGroup *tp_group(int64_t id, int k);   /* made on first use; nullptr when its memory could not be had */
bool tp_cpu_collective(const TpColl &c, const TpShape &sh, const float *x, float *out);
/* The host side of a launch. A collective's kernel spins on its device until every peer's kernel runs. A host thread that launches one and goes on
 * can then block in a driver call (the lazy load of the next kernel it launches, which waits for the device) while holding ggml-cuda's launch mutex,
 * which a peer's thread needs to reach its own collective: the group deadlocks. So no rank launches collective n before every rank's host reached it
 * (the launch itself takes no lock of ggml's). n collectives at once (a CUDA graph's): wait false, the count only (its kernels are loaded already).
 * False (the group's error set) when a peer did not arrive within the timeout or the group failed. */
bool tp_arrive(const TpColl &c, int64_t n, bool wait);
bool tp_group_error(int64_t id, char *msg, size_t n);   /* true (msg set) when the group failed */

extern "C" {
void skein_ggml_tp_reset(int64_t id);     /* the counters and flags of every rank back to the start, the error cleared (no run of the group in flight) */
void skein_ggml_tp_release(int64_t id);   /* the group's memory freed */
void skein_ggml_tp_fail(int64_t id, int k, int rank);   /* a device failed on its own: the others stop */
#ifdef SKEIN_GGML_CUDA_KERNELS
void *skein_tp_pinned_alloc(size_t bytes);
void skein_tp_pinned_free(void *p);
void skein_tp_dev_reset(int64_t id);
void skein_tp_dev_release(int64_t id);
#endif
}
