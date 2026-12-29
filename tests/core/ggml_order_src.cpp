// SPDX-License-Identifier: MIT OR Apache-2.0
// (ordering-only sources) the ggml plugin counts a node's operands without the sources that only order it (plugins/ggml/order_src.h). Regression:
// fuse_bf16_casts() appends the node that writes a cast to each reader of the cast, for ordering; a generated kernel's launch counted "every non-null
// source" as operands, so such a reader's pointers were shifted by one and each result was written to the address of another (finite wrong values).
#include "order_src.h"
#include <cstdio>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); fails++; } } while (0)

int main()
{
	int a, b, c;
	const void *plain[16] = { &a, &b };                 /* a node as built: two operands */
	const void *ordered[16] = { &a, &b, &c };           /* the same, after fuse_bf16_casts() gave it the writer c in the free slot 2 */
	const void *middle[16] = { &a, &c, &b };            /* (an ordering source is only ever appended, but the count must not depend on that) */
	CHECK(order_src_operands(plain, 16, 0) == 2, "a plain node has 2 operands");
	CHECK(order_src_operands(ordered, 16, 0) == 3, "without the mask every source is an operand");
	CHECK(order_src_operands(ordered, 16, 1u << 2) == 2, "a node with an ordering source in slot 2 has 2 operands (the launch passed 3 pointers before its results)");
	CHECK(order_src_operands(middle, 16, 1u << 1) == 1, "operands end at the first ordering source");
	const void *full[4] = { &a, &b, &c, &a };
	CHECK(order_src_operands(full, 4, 0) == 4, "a node with every slot used");
	CHECK(order_src_operands(full, 4, 1u << 3) == 3, "the last slot an ordering source");
	if (!fails) puts("ggml order_src: ok");
	return fails ? 1 : 0;
}
