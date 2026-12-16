/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* kernel_spirv: a generated kernel's source compiled for the "spirv" target (Vulkan): a SPIR-V module whose capabilities are the device's numerics
 * ("infnan": SignedZeroInfNanPreserve and its execution mode, added to Slang's module), whose remainder of signed integers is made of the quotient
 * (SK_SREM: OpSRem is not C's on every driver), whose x - x is not folded; and erf, which Slang has no SPIR-V for, refused. Compiled by the bundled Slang
 * alone (no glslang). Prints what it checked; exit 0 on success, 77 (skipped) where Slang is not found. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "skein.h"
#include "skein_plugin.h"

static const char *src =
	"// skein-kernel: f32 i32 ; f32\n// test\n"
	"float sk_rh(float x) { return float(half(x)); }\n"
	"float sk_rb(float x) { uint u = asuint(x); return asfloat(u & 0xffff0000u); }\n"
	"float sk_max(float a, float b) { return isnan(a) || isnan(b) ? a + b : max(a, b); }\n"
	"float sk_sub0(float x) { __target_switch { case cuda: __intrinsic_asm \"($0 - $0)\"; } }\n"
	"[shader(\"compute\")]\n[numthreads(32, 1, 1)]\n"
	"void skein_kernel(uint3 sk_group : SV_GroupID, uint3 sk_thread : SV_GroupThreadID, SK_PARAMS)\n{\n"
	"\tint i = int(sk_thread.x);\n\tint q = LD_1(i);\n\tint r = SK_SREM(q, 3);\n\tST_0(i, sk_sub0(LD_0(i)) + float(r));\n}\n";

/* the module's instructions after its 5-word header: the capabilities (OpCapability 17) come first, the execution modes (OpExecutionMode 16) later */
static int has_cap(const uint32_t *w, size_t n, uint32_t cap)
{
	for (size_t i = 5; i < n && ((w[i] & 0xffff) == 17 || (w[i] & 0xffff) == 10); i += w[i] >> 16) if ((w[i] & 0xffff) == 17 && w[i + 1] == cap) return 1;
	return 0;
}
static int has_mode(const uint32_t *w, size_t n, uint32_t mode)
{
	for (size_t i = 5; i < n; i += w[i] >> 16) if ((w[i] & 0xffff) == 16 && w[i + 2] == mode) return 1;
	return 0;
}

int main(void)
{
	if (sk_kernel_available("spirv") != SK_OK) { printf("skip: %s\n", sk_last_error()->message); return 77; }
	const int32_t held[3] = { SK_FLOAT32, SK_INT32, SK_FLOAT32 };
	sk_kernel_target t = { sizeof t, "spirv", "infnan", "test", held, 3 };
	sk_kernel_code c;
	if (sk_kernel_compile(src, "skein_kernel", &t, &c) != SK_OK) { printf("FAIL: %s\n", sk_last_error()->message); return 1; }
	const uint32_t *w = (const uint32_t *)c.code;
	size_t n = c.size / 4;
	if (c.size % 4 || n < 6 || w[0] != 0x07230203u) { printf("FAIL: not a SPIR-V module\n"); return 1; }
	if (!has_cap(w, n, 4466) || !has_mode(w, n, 4461)) { printf("FAIL: no SignedZeroInfNanPreserve\n"); return 1; }
	if (!has_cap(w, n, 5347)) { printf("FAIL: no PhysicalStorageBufferAddresses\n"); return 1; }
	/* OpFSub of x with itself would be folded to 0: the kernel computes |x| * 0 (OpFMul), and the remainder is OpSDiv, OpIMul and OpISub, no OpSRem of the data */
	int srem = 0, fsub = 0, sdiv = 0;
	for (size_t i = 5; i < n; i += w[i] >> 16) { uint32_t op = w[i] & 0xffff; srem += op == 138; fsub += op == 131; sdiv += op == 135; }
	if (sdiv < 1 || srem != 0 || fsub != 0) { printf("FAIL: OpSRem %d OpFSub %d OpSDiv %d\n", srem, fsub, sdiv); return 1; }
	sk_kernel_code_free(&c);
	/* without "infnan" the mode is not added */
	t.arch = "";
	if (sk_kernel_compile(src, "skein_kernel", &t, &c) != SK_OK) { printf("FAIL: %s\n", sk_last_error()->message); return 1; }
	if (has_mode((const uint32_t *)c.code, c.size / 4, 4461)) { printf("FAIL: SignedZeroInfNanPreserve without it asked\n"); return 1; }
	sk_kernel_code_free(&c);
	/* erf: no SPIR-V implementation, refused */
	const char *with_erf = "// skein-kernel: f32 ; f32\n// test\nfloat sk_max(float a, float b) { return a + b; }\nfloat v = sk_erf(1.0f);\n";
	t.nheld = 2;
	if (sk_kernel_compile(with_erf, "skein_kernel", &t, &c) == SK_OK) { printf("FAIL: erf compiled for SPIR-V\n"); return 1; }
	if (!strstr(sk_last_error()->message, "erf")) { printf("FAIL: the refusal does not name erf: %s\n", sk_last_error()->message); return 1; }
	printf("ok\n");
	return 0;
}
