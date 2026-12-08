<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* matmul's numerical contract (op_schema('matmul'); README-PHP.md, "Matmul precision"), relative to S = the sum of |a b| of each output:
 * 'medium' (2^-7 + 2^-16 + K 2^-24) S (both operands may be rounded to BFloat16), 'high' (2^-10 + K 2^-24) S (TF32-class), 'highest' K 2^-24 S.
 * Every test of a product's or a convolution's precision checks against this one statement of it (widen round 13: the tests had bounds of their
 * own, and 'medium' said 2^-8 + 2^-17, one operand's rounding, which BFloat16 products of two rounded operands exceed) */
function matmul_bound(string $precision, int $K = 0): float
{
    return ['medium' => 2 ** -7 + 2 ** -16, 'high' => 2 ** -10, 'highest' => 0.0][$precision] + $K * 2 ** -24;
}
