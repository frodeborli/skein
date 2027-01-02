// SPDX-License-Identifier: MIT OR Apache-2.0
/* Generated kernels (compiler round 1): a part of a graph as one kernel in Slang, an EXTERNAL node "skein.kernel" whose decomposition is that
 * part (skein_plugin.h, "generated kernels"). kernel.cpp. */
#pragma once

#include "core.h"
#include <string>
#include <map>
#include <set>
#include <vector>

namespace sk {
namespace kgen {

/* The part of the graph made since node serial `start` (expr_serial_now() before it was built) that computes outs: the results of a parallel
 * foreach over `rows` rows (each out [rows, ...]). Formed into one generated kernel: outs replaced by the kernel node's results (the references
 * taken over) and true, note saying what it is. false: it is not a kernel of the shape the generator knows; note says why, outs unchanged. */
bool form_rows(sk_context *ctx, uint64_t start, std::vector<sk_expr *> &outs, int64_t rows, const std::string &origin, std::string &note);

/* (compiler round 10) The runs of one parallel foreach over tiles of several shapes (decision 42: a shorter last tile) as ONE generated
 * kernel. A part: the nodes made since `start` that compute `out` [rows, ...], as form_rows takes them. `joined`: the value the parts'
 * outs were joined into by reshapes and concatenations made after node serial join_start; a row of a part lies in it at element
 * base + (row / cols) * stride + (row % cols) * (out's elements a row). True: joined replaced by the kernel node's result (the reference
 * taken over), and the node's decomposition is `apart` (the same value over the same operands, made with a kernel per part: what a
 * backend that does not take the joined node runs). false: note says why; nothing changed (the caller keeps `apart`).
 * src_start: the node serial before the loop's source was built: the views made since (the runs' tiles: blocks of the source,
 * reshaped) are read through, the tensor under them the operand (UINT64_MAX: none) */
struct JoinPart { uint64_t start; sk_expr *out; int64_t rows, cols, base, stride; };
bool form_joined(sk_context *ctx, const std::vector<JoinPart> &parts, uint64_t src_start, uint64_t join_start, sk_expr *&joined, sk_expr *apart, const std::string &origin, std::string &note);

/* (compiler round 2) fusion: the element-wise and row-wise operations among the trees of roots in groups (no cycle through a node outside a
 * group), each group of two or more operations that would be kernels of their own formed into one generated kernel. replace: per value a group
 * computes that is read outside it (or a root), the kernel's result (a reference the caller releases). notes: per group, what was formed or why not */
SK_API void fuse(sk_context *ctx, const std::vector<sk_expr *> &roots, std::map<const sk_expr *, sk_expr *> &replace, std::vector<std::string> &notes,   /* (SK_API: tests/core/compile_leaks.cpp) */
	const std::map<const sk_expr *, std::vector<int64_t>> *sizes = nullptr,   /* sizes: per node its dimensions at a run's sizes (kernels made for them) */
	const std::set<const sk_expr *> *leave = nullptr,   /* leave: nodes no group takes (what the backend computes inside operations of its own: sk_backend.own_steps) */
	std::map<const void *, std::vector<const sk_expr *>> *formed = nullptr,   /* formed: per kernel formed (by its node's ext), the graph's nodes it computes */
	const std::vector<std::vector<const sk_expr *>> *replay = nullptr,   /* replay: the groups of an earlier plan of the same class, formed as they are, none split: fusion's cache */
	double *peak = nullptr);   /* peak[2]: the most bytes the plan holds at once by fusion's measure (the memory rule's figures), unfused and its groups formed */
/* (compiler 4) the memory rule without its margin, this thread's fusion (a plan of a graph compiled again after the plan made with the margin did
 * not fit its device: sk_graph::fuse_strict) */
extern thread_local bool fuse_strict;
/* the memory rule's margin: a group is formed while the plan holds at most this much more than unfused, at its peak, by fusion's measure of
 * everything it holds (its values, weights and inputs). What fusion cannot know in advance: the backend's temporaries and scratch, its allocator's
 * fragmentation, the measure's error. One figure: placement and residency keep none of their own (they count measured temporaries) */
constexpr double FUSE_MEMORY_MARGIN = 0.05;

/* a generated kernel step's id: the first 8 hex digits of its source's hash, as SKEIN_FUSE_DEBUG's notes name it ("kernel d315c1ff: ..."); ""
 * for a step without a source */
std::string kernel_id(const sk_step &s);

/* the name of the EXTERNAL node of a generated kernel */
constexpr const char *KERNEL_NAME = "skein.kernel";

} // namespace kgen
} // namespace sk
