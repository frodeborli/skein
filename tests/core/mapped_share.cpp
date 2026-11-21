// SPDX-License-Identifier: MIT OR Apache-2.0
/* map_file() (core/src/mapped.h): a file mapped again while a mapping of it lives is that mapping (round 84: SkeinLang's prefill and decode
 * programs each mapped the checkpoint, so the ggml plugin, which shares weights by their host memory, kept two copies of 2273 MiB); a file
 * whose last mapping is released, or that changed, is mapped anew */
#include "mapped.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static int bad = 0;
#define CHECK(c, what) do { if (!(c)) { fprintf(stderr, "FAIL %s\n", what); bad = 1; } } while (0)

static void write_file(const std::string &p, const char *s)
{
	FILE *f = fopen(p.c_str(), "wb");
	if (!f) { perror(p.c_str()); exit(2); }
	fputs(s, f);
	fclose(f);
}

int main()
{
	char dir[] = "/tmp/skein-mapped-XXXXXX";
	if (!mkdtemp(dir)) { perror("mkdtemp"); return 2; }
	std::string a = std::string(dir) + "/a", b = std::string(dir) + "/b";
	write_file(a, "the same bytes");
	write_file(b, "the same bytes");
	sk::FileMap *m1 = sk::map_file(a), *m2 = sk::map_file(a), *m3 = sk::map_file(b);
	CHECK(m1 && m2 && m3, "the files map");
	CHECK(m1 == m2 && m1->base == m2->base, "a file mapped twice is one mapping");
	CHECK(m3 != m1, "another file with the same bytes is its own mapping");
	sk::map_release(m2);
	CHECK(m1->rc.load() == 1, "a release of the shared mapping leaves the other holder's");
	sk::map_release(m1);
	sk::map_release(m3);
	write_file(a, "other bytes, longer");
	sk::FileMap *m4 = sk::map_file(a);
	CHECK(m4 && m4->len == 19 && !memcmp(m4->base, "other bytes, longer", 19), "a changed file is mapped anew");
	sk::FileMap *m5 = sk::map_file(a);
	CHECK(m5 == m4, "and shared again");
	sk::map_release(m5);
	sk::map_release(m4);
	remove(a.c_str()); remove(b.c_str()); rmdir(dir);
	if (!bad) printf("mapped_share: ok\n");
	return bad;
}
