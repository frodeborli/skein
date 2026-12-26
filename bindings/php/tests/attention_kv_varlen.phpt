--TEST--
(compiler 4, item 1+4) attention_kv over a flat token batch (varlen, FlashAttention's cu_seqlens): q, k, v [1, N, ..] hold every sequence's tokens one after another; sequence s is the tokens starts[s] .. starts[s + 1] - 1 from position positions[s] in slot slots[s]. Each sequence's output and cache equal its own one-sequence attention_kv over its slot; a sequence of no tokens and an unused slot are untouched; both cache layouts, with and without a window
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/attention_kv_varlen.inc';
varlen_check([]);
?>
--EXPECT--
attention_kv varlen Float32 D=16 heads window=0 reference: each sequence its own attention_kv, slots 3 and 4 untouched
attention_kv varlen Float32 D=16 heads window=3 reference: each sequence its own attention_kv, slots 3 and 4 untouched
attention_kv varlen Float32 D=16 positions window=0 reference: each sequence its own attention_kv, slots 3 and 4 untouched
attention_kv varlen Float32 D=16 positions window=3 reference: each sequence its own attention_kv, slots 3 and 4 untouched
