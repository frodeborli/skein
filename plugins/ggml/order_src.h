// SPDX-License-Identifier: MIT OR Apache-2.0
// (ordering-only sources) The operands of a ggml node of the plugin: its sources up to the first empty slot, without the ones that only order it.
// fuse_bf16_casts() lets a reader of a cast read the node that writes the cast too (ggml runs a node after its sources); the slot of that extra source is
// recorded in a mask (a bit for each slot, Plan::order_src), and what launches a kernel by its operands (a generated kernel: the pointers of its operands,
// then of its results) counts them with this, not by every non-null source.
#pragma once
#include <cstdint>

inline int order_src_operands(const void *const *src, int nsrc, uint32_t order_mask)
{
	int n = 0;
	while (n < nsrc && src[n] && !(order_mask >> n & 1)) n++;
	return n;
}
