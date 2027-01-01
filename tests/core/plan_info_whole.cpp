// SPDX-License-Identifier: MIT OR Apache-2.0
/* plan_info_of() (core/src/graph.cpp; compiler 4): a backend's plan_info() read whole. A backend cuts an object longer than its buffer at n - 1
 * bytes (sk_backend.plan_info), and libskein asks again with more room. Before, every caller read it into 4 KB: a longer object came cut (the
 * ggml plugin then left its "kernels" part out without a word). Here a backend whose object is 10,000 bytes: 4 KB of it is cut, plan_info_of()
 * has it all; a backend without the function gives "" */
#include "core.h"
#include "graph.h"
#include <cstdio>
#include <cstring>
#include <string>

static int bad = 0;
#define CHECK(c, what) do { if (!(c)) { fprintf(stderr, "FAIL %s\n", what); bad = 1; } } while (0)

static std::string big()
{
	std::string s = "{\"nodes\":1,\"kernels\":{\"pad\":\"";
	s.append(10000 - s.size() - 3, 'x');
	return s + "\"}}";
}

static void info(void *, void *, char *buf, size_t n)   /* (as the contract says: cut at n - 1) */
{
	std::string s = big();
	size_t w = std::min(s.size(), n - 1);
	memcpy(buf, s.data(), w);
	buf[w] = 0;
}

int main()
{
	sk_backend b{};
	b.struct_size = sizeof b;
	b.plan_info = info;
	int plan = 0;
	char four[4096];
	b.plan_info(b.state, &plan, four, sizeof four);
	CHECK(strlen(four) == sizeof four - 1, "a 4 KB read of a 10,000-byte object is cut (the buffer filled)");
	std::string whole = sk::plan_info_of(b, &plan);
	CHECK(whole == big(), "plan_info_of() reads the whole object");
	sk_backend none{};
	none.struct_size = sizeof none;
	CHECK(sk::plan_info_of(none, &plan).empty(), "a backend without plan_info(): nothing");
	if (!bad) printf("ok\n");
	return bad;
}
