// SPDX-License-Identifier: MIT OR Apache-2.0
/* Generated kernels (compiler round 1): a part of a graph as one kernel in Slang, an EXTERNAL node "skein.kernel" whose decomposition is that
 * part (skein_plugin.h, "generated kernels"). kernel.cpp. */
#pragma once

#include "core.h"
#include <string>
#include <vector>

namespace sk {
namespace kgen {

/* The part of the graph made since node serial `start` (expr_serial_now() before it was built) that computes outs: the results of a parallel
 * foreach over `rows` rows (each out [rows, ...]). Formed into one generated kernel: outs replaced by the kernel node's results (the references
 * taken over) and true, note saying what it is. false: it is not a kernel of the shape the generator knows; note says why, outs unchanged. */
bool form_rows(sk_context *ctx, uint64_t start, std::vector<sk_expr *> &outs, int64_t rows, const std::string &origin, std::string &note);

/* the name of the EXTERNAL node of a generated kernel */
constexpr const char *KERNEL_NAME = "skein.kernel";

} // namespace kgen
} // namespace sk
