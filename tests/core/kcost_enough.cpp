// SPDX-License-Identifier: MIT OR Apache-2.0
/* kcost_enough() (core/src/kcost.h; compiler 4): the rounds a measurement of a kernel against its operations runs, counted. A far call (one
 * program more than twice another) stops at 4 rounds; a close call still gets all 16, and runs on past them while two programs are within 15%
 * (the kernel's two, where it is the faster: to 96 or a tenth of a second). Before, every call ran 16 rounds: the q norm's kernel at 3.8 ms against 0.16 for its operations took 190 ms */
#include "kcost.h"
#include <cstdio>

static int bad = 0;
#define CHECK(c, what) do { if (!(c)) { fprintf(stderr, "FAIL %s\n", what); bad = 1; } } while (0)

/* the rounds run for programs of these least times, each round taking ms_a_round */
static int rounds_for(const std::vector<double> &least, double ms_a_round)
{
	int r = 0;
	while (r < 96) { r++; if ((r % 16 == 0 || r == 4) && sk::kcost_enough(least, r, r * ms_a_round)) break; }
	return r;
}

int main()
{
	/* (kernel, operations, kernel: the measurement of a kernel's decision) */
	CHECK(rounds_for({ 3785, 157, 3790 }, 0.1) == 4, "a kernel 24 times its operations: 4 rounds");
	CHECK(rounds_for({ 100, 250, 101 }, 0.1) == 4, "operations 2.5 times the kernel: 4 rounds");
	CHECK(rounds_for({ 100, 190, 101 }, 0.1) >= 16, "1.9 times apart: all 16 rounds");
	CHECK(rounds_for({ 190, 100, 191 }, 0.1) == 16, "the kernel 1.9 times its operations: 16 rounds");
	CHECK(rounds_for({ 150, 100, 151 }, 0.1) == 16, "1.5 times: 16 rounds");
	CHECK(rounds_for({ 100, 105, 101 }, 0.1) == 96, "5% apart, fast: on to 96");
	CHECK(rounds_for({ 100, 105, 101 }, 2.0) == 64, "5% apart, 2 ms a round: past a tenth of a second at the 64th");
	CHECK(rounds_for({ 100 }, 0.1) == 16, "one program: 16 rounds");
	if (!bad) printf("ok\n");
	return bad;
}
