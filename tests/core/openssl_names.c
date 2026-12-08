/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* skein.h after OpenSSL's headers (issue #2): OpenSSL's stack.h defines sk_value (and other sk_ names) as macros, so a public name of
 * skein.h that is one of them breaks every translation unit including both, PHP's static build with openssl among them. This only
 * has to compile and link. */
#include <openssl/stack.h>
#include <openssl/ssl.h>
#include "skein.h"

int main(void) {
	sk_operand v = { 0 };
	v.kind = SK_OPERAND_INT;
	return v.kind == SK_OPERAND_INT ? 0 : 1;
}
