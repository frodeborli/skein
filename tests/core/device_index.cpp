// SPDX-License-Identifier: MIT OR Apache-2.0
/* device_index() (core/src/core.h; archs round 6): a policy's device named through its backend ("node:black/ggml-cuda:0") finds the device the
 * backend lists as "black/ggml-cuda:0". keeps_q8_1() compared the two with a bare equality, so numerics 'auto' resolved to exact on a node
 * target, the activation quantisations were stripped, and the Nemotron-H 30B's prefill asked a node for a 117 GB compile */
#include "core.h"
#include <cstdio>

static int bad = 0;
#define CHECK(c, what) do { if (!(c)) { fprintf(stderr, "FAIL %s\n", what); bad = 1; } } while (0)

int main()
{
	sk::BackendRec be;
	be.name = "node";
	sk_backend_device ds[2] = {};
	ds[0].struct_size = ds[1].struct_size = sizeof(sk_backend_device);
	ds[0].name = "black/ggml-cuda:0"; ds[0].flags = SK_DEVICE_Q8_1_PRODUCTS;
	ds[1].name = "black/ggml-cpu:0";
	CHECK(sk::device_index(&be, ds, 2, "") == 0, "no device named: the first");
	CHECK(sk::device_index(&be, ds, 2, "black/ggml-cpu:0") == 1, "a device by the name the backend lists");
	CHECK(sk::device_index(&be, ds, 2, "node:black/ggml-cuda:0") == 0, "a device named through its backend");
	CHECK(sk::device_index(&be, ds, 2, "node:black/ggml-cpu:0") == 1, "the other one, through its backend");
	CHECK(sk::device_index(&be, ds, 2, "ggml:black/ggml-cuda:0") == -1, "through another backend: none");
	CHECK(sk::device_index(&be, ds, 2, "black/ggml-vulkan:0") == -1, "an unknown device: none");
	CHECK(sk::device_index(&be, ds, 0, "") == -1, "no devices: none");
	CHECK((ds[sk::device_index(&be, ds, 2, "node:black/ggml-cuda:0")].flags & SK_DEVICE_Q8_1_PRODUCTS) != 0, "the flag of the device found (what keeps_q8_1() reads)");
	return bad;
}
