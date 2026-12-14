/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* slang_find <libskein.so>: opens that libskein (not the one this program was linked to) and asks whether generated kernels can be compiled for
 * CUDA. Prints "available" or the reason; exit 0 for both (tests/core/slang_layout.sh reads what it says). */
#include <dlfcn.h>
#include <stdio.h>
#include "skein.h"
#include "skein_plugin.h"

int main(int argc, char **argv)
{
	if (argc < 2) { fprintf(stderr, "usage: slang_find <libskein.so>\n"); return 2; }
	void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
	if (!h) { printf("cannot open %s: %s\n", argv[1], dlerror()); return 2; }
	sk_status (*avail)(const char *) = (sk_status (*)(const char *))dlsym(h, "sk_kernel_available");
	const sk_error *(*last)(void) = (const sk_error *(*)(void))dlsym(h, "sk_last_error");
	if (!avail || !last) { printf("no sk_kernel_available\n"); return 2; }
	if (avail("cuda") == SK_OK) { printf("available\n"); return 0; }
	printf("%s\n", last()->message);
	return 0;
}
