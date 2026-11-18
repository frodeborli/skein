// SPDX-License-Identifier: MIT OR Apache-2.0
/* Robustness fuzz of libskein's ONNX importer: models are damaged (truncated, bytes flipped, varints and lengths overwritten, spans
 * duplicated or cut) and loaded with sk_onnx_load(); every outcome but a crash, a hang or a sanitizer report is fine (an error, or a graph).
 *
 *   cc -fsanitize=address,undefined -I core/include tools/fuzz/onnx_fuzz.c -L<build>/cmake/core -lskein -o onnx_fuzz
 *   onnx_fuzz <iterations> <seed> <dir for the damaged files> model.onnx...
 */
#include "skein.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng;
static uint64_t next(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

static unsigned char *slurp(const char *path, size_t *n)
{
	FILE *f = fopen(path, "rb");
	unsigned char *p;
	long len;

	if (!f) return NULL;
	fseek(f, 0, SEEK_END); len = ftell(f); fseek(f, 0, SEEK_SET);
	p = malloc(len > 0 ? (size_t)len : 1);
	*n = len > 0 && fread(p, 1, (size_t)len, f) == (size_t)len ? (size_t)len : 0;
	fclose(f);
	return p;
}

int main(int argc, char **argv)
{
	sk_context *ctx;
	sk_context_options o;
	long iters = argc > 1 ? atol(argv[1]) : 1000;
	int nmodels = argc - 4, ok = 0, failed = 0;
	char path[1024];

	if (argc < 5) { fprintf(stderr, "usage: onnx_fuzz <iterations> <seed> <dir> model.onnx...\n"); return 2; }
	rng = (uint64_t)atoll(argv[2]) * 0x9e3779b97f4a7c15ull + 1;
	memset(&o, 0, sizeof o);
	o.struct_size = sizeof o;
	if (sk_context_create(&o, &ctx) != SK_OK) { fprintf(stderr, "no context: %s\n", sk_last_error()->message); return 1; }
	snprintf(path, sizeof path, "%s/fuzz-%d.onnx", argv[3], (int)atoi(argv[2]));
	for (long it = 0; it < iters; it++) {
		size_t n, m;
		unsigned char *src = slurp(argv[4 + next() % (uint64_t)nmodels], &n), *buf;
		int edits = 1 + (int)(next() % 4);
		FILE *f;
		sk_graph *g = NULL;

		if (!src || !n) { free(src); continue; }
		buf = malloc(n * 2 + 64);
		memcpy(buf, src, n);
		m = n;
		for (int e = 0; e < edits; e++) {
			size_t at = m ? (size_t)(next() % m) : 0;

			switch (next() % 6) {
			case 0: m = at; break;                                                        /* truncate */
			case 1: if (m) buf[at] ^= (unsigned char)(1u << (next() % 8)); break;           /* flip a bit */
			case 2: if (m) buf[at] = (unsigned char)next(); break;                          /* a random byte */
			case 3: if (m + 10 <= n * 2 + 64) { memmove(buf + at + 10, buf + at, m - at); for (int k = 0; k < 9; k++) buf[at + k] = 0xff; buf[at + 9] = 0x01; m += 10; } break;   /* a huge varint */
			case 4: { size_t len = m - at < 64 ? m - at : 64; if (m + len <= n * 2 + 64) { memmove(buf + at + len, buf + at, m - at); m += len; } break; }   /* a span duplicated */
			default: { size_t len = (size_t)(next() % 32); if (at + len > m) len = m - at; memmove(buf + at, buf + at + len, m - at - len); m -= len; }   /* a span cut */
			}
		}
		f = fopen(path, "wb");
		if (!f) { perror(path); return 1; }
		fwrite(buf, 1, m, f);
		fclose(f);
		if (sk_onnx_load(ctx, path, NULL, &g) == SK_OK) { ok++; sk_graph_release(g); } else failed++;
		free(buf);
		free(src);
	}
	remove(path);
	sk_context_release(ctx);
	sk_shutdown();
	printf("%ld damaged models: %d loaded, %d refused, no crash\n", iters, ok, failed);
	return 0;
}
