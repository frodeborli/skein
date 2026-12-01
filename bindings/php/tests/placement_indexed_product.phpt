--TEST--
placement (round 103): a gather of weights (a take from a weight, cast, reshaped and permuted) read only by a product is an indexed product (ggml's mul_mat_id): the gathered copy is never made and the estimate does not count it. 64 tokens, 8 of 64 experts each: the copy in Float32 is 256 MB, the weights 16 MB; on a 128 MB device the program fits, its activations under 32 MB (it counted the copy: 48 GB of activations for Qwen3.8-35B-A3B's prefill of 512 tokens, which "did not fit" a 3090 and a 46 GB device)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Cast, MatMul, Permute, Reshape, Take};

[$T, $k, $E, $I, $H] = [64, 8, 64, 512, 256];
$w = Buffer::fromString(str_repeat("\0", $E * $I * $H * 2))->view(DType::Float16, [$E, $I, $H]);
$x = new Input('x', DType::Float32, [$T, 1, 1, $H]);
$ids = new Input('ids', DType::Int32, [$T * $k]) + 0;   // (computed, as a router's: an input's lookup is made on the host and sent)
$g = new Permute(new Reshape(new Cast(new Take($w, $ids, 0), DType::Float32), [$T, $k, $I, $H]), [0, 1, 3, 2]);
$y = new MatMul($x, $g);   // [T, k, 1, I]
$sim = ['a' => ['kind' => 'cuda', 'memory' => '24G', 'backend' => 'ggml', 'bw_gbps' => 900, 'link_gbps' => 24]];
$p = (new Skein\Project(backend: 'auto', options: ['devices' => ['a' => '128M'], 'simulate' => $sim]))->placement(new Graph(['y' => $y]));
$s = $p["stages"][0];
echo 'stages: ', count($p['stages']), '; activations under 32 MB: ', $s['activations'] < 32 << 20 ? 'yes' : 'no (' . $s['activations'] . ')', "\n";
?>
--EXPECT--
stages: 1; activations under 32 MB: yes
