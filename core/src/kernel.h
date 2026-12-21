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

/* (compiler round 2) fusion: the element-wise and row-wise operations among the trees of roots in groups (no cycle through a node outside a
 * group), each group of two or more operations that would be kernels of their own formed into one generated kernel. replace: per value a group
 * computes that is read outside it (or a root), the kernel's result (a reference the caller releases). notes: per group, what was formed or why not */
void fuse(sk_context *ctx, const std::vector<sk_expr *> &roots, std::map<const sk_expr *, sk_expr *> &replace, std::vector<std::string> &notes,
	const std::map<const sk_expr *, std::vector<int64_t>> *sizes = nullptr,   /* sizes: per node its dimensions at a run's sizes (kernels made for them) */
	const std::set<const sk_expr *> *leave = nullptr,   /* leave: nodes no group takes (what the backend computes inside operations of its own: sk_backend.own_steps) */
	std::map<const void *, std::vector<const sk_expr *>> *formed = nullptr);   /* formed: per kernel formed (by its node's ext), the graph's nodes it computes */

/* a generated kernel step's id: the first 8 hex digits of its source's hash, as SKEIN_FUSE_DEBUG's notes name it ("kernel d315c1ff: ..."); ""
 * for a step without a source */
std::string kernel_id(const sk_step &s);

/* the name of the EXTERNAL node of a generated kernel */
constexpr const char *KERNEL_NAME = "skein.kernel";

} // namespace kgen
} // namespace sk
