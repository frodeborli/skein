// SPDX-License-Identifier: MIT OR Apache-2.0
// (residency) the room a tensor made resident may take of a device under its project's budget: the cap less weights, state and the promoted tensors
// no live graph's state row names. (a) a promotion that does not fit the cap has no room; (b) a promoted tensor a row names is not counted twice.
#include "graph.h"
#include <cstdio>
#include <cstdlib>

static int bad;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); bad++; } } while (0)

int main()
{
	const uint64_t W = 300, cap = 750;   // three weights of 300 in a budget of 750
	int a, b, c;                         // the device addresses of three promoted tensors
	// nothing promoted, no state: the whole cap
	CHECK(sk::residency_room(cap, 0, 0, {}, {}) == cap);
	// (b) the first weight promoted and named by a graph's state row (the row counts it in state): the room is cap - W, once
	std::map<const void *, uint64_t> rows{ { &a, W } };
	CHECK(sk::residency_room(cap, 0, W, rows, { { &a, W } }) == cap - W);
	// the second too: room 150: the third (300) does not fit, (a) refused
	rows[&b] = W;
	const uint64_t room = sk::residency_room(cap, 0, 2 * W, rows, { { &a, W }, { &b, W } });
	CHECK(room == cap - 2 * W);
	CHECK(room < W);
	// a promoted tensor whose graph is gone (no row names it) takes room by the charge alone
	CHECK(sk::residency_room(cap, 0, 0, {}, { { &a, W } }) == cap - W);
	CHECK(sk::residency_room(cap, 0, 0, {}, { { &a, W }, { &b, W } }) == cap - 2 * W);
	// a row of another tensor does not hide a charge
	CHECK(sk::residency_room(cap, 0, W, { { &c, W } }, { { &a, W } }) == cap - 2 * W);
	// over the cap: none, not a wrapped figure
	CHECK(sk::residency_room(cap, 0, 0, {}, { { &a, W }, { &b, W }, { &c, W } }) == 0);
	CHECK(sk::residency_room(cap, 800, 0, {}, {}) == 0);
	if (!bad) puts("residency_room ok");
	return bad ? 1 : 0;
}
