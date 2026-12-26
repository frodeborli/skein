--TEST--
(compiler 4, item 1+4) gated_delta_rule, causal_conv1d and ssm_scan over a flat token batch (FLA's, vLLM's and Mamba2's cu_seqlens): q .. beta, or x, [1, N, ..] hold every sequence's tokens one after another, the states one per sequence, starts [S + 1]. Each sequence's outputs and new state equal its own op over its state (lengths 5, 1, 0 and 3: the recurrent form of one token and the chunked one); a sequence of no tokens keeps its state
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/recurrent_varlen.inc';
recurrent_varlen_check([]);
?>
--EXPECT--
gated_delta_rule varlen reference: each sequence its own gated_delta_rule, the empty one's state as it was
ssm_scan varlen reference: each sequence its own ssm_scan, the empty one's state as it was
causal_conv1d varlen reference: each sequence its own causal_conv1d, the empty one's state as it was
causal_conv1d varlen silu reference: each sequence its own causal_conv1d, the empty one's state as it was
