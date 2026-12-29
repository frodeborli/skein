// SPDX-License-Identifier: MIT OR Apache-2.0
// type_bytes() (core/src/core.h), the bytes a plan's memory measure counts for a value: a value of unknown dtype (-1) took desc(-1), the table's
// element before its first (UBSan: "index -1 out of bounds for type 'DTypeDesc [47]'", kernel.cpp's value_bytes, saved_activations_bf16.phpt under
// tools/asan.sh). Built with UBSan where the compiler has it, with a trap on the finding: the old read fails this test.
#include "core.h"
#include <cstdio>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); fails++; } } while (0)

int main()
{
	sk::Type t;
	t.ndim = 2; t.dims[0] = 3; t.dims[1] = 5;
	t.dtype = SK_FLOAT16;
	CHECK(sk::type_bytes(t) == 30.0, "a [3, 5] Float16 is 30 bytes, not %g", sk::type_bytes(t));
	t.dtype = -1;
	CHECK(sk::type_bytes(t) == 60.0, "a [3, 5] of unknown dtype counts 4 bytes an element, not %g", sk::type_bytes(t));
	t.dtype = SK_DTYPE_COUNT;
	CHECK(sk::type_bytes(t) == 60.0, "a dtype past the table counts 4 bytes an element");
	t.dtype = SK_FLOAT32; t.dims[1] = -1;
	CHECK(sk::type_bytes(t) == 12.0, "an unknown dimension counts 1");
	t.ndim = 0; t.dtype = -1;
	CHECK(sk::type_bytes(t) == 4.0, "a scalar of unknown dtype is 4 bytes");
	if (!fails) puts("type_bytes: ok");
	return fails ? 1 : 0;
}
