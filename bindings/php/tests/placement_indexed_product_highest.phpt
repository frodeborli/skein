--TEST--
placement (archs round 6): the indexed product of a gather of weights at matmulPrecision 'highest' on a device with emulated Float32 products does not count the gathered copy either (three times the operand: a 128-expert MoE's chunk came to 21.5 GB), and the estimate scales with the tokens of the chunk
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); if (!in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip no ggml-cuda device (its Float32 products are the emulated ones)'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Cast, MatMul, Permute, Reshape, Take};

function acts(int $T): int {
    [$k, $E, $I, $H] = [8, 64, 512, 256];
    $w = Buffer::fromString(str_repeat("\0", $E * $I * $H * 2))->view(DType::Float16, [$E, $I, $H]);
    $x = new Cast(new Cast(new Input('x', DType::Float32, [1, $T * $k, 1, $H]), 'q8_1'), DType::Float32);   /* (the model's form: what the ggml plugin runs as mul_mat_id) */
    $ids = new Input('ids', DType::Int32, [1, $T * $k]) + 0;
    $g = new Permute(new Cast(new Take($w, $ids, 0), DType::Float32), [0, 1, 3, 2]);
    $p = (new Skein\Project(backend: 'ggml', matmulPrecision: 'highest', options: ['devices' => ['ggml:ggml-cuda:0' => '1G']]))->placement(new Graph(['y' => new MatMul($x, $g)]));
    return $p['stages'][0]['activations'];
}
$a64 = acts(64); $a256 = acts(256);
echo 'T=64 under 32 MB: ', $a64 < 32 << 20 ? 'yes' : "no ($a64)", "\n";
echo 'T=256 scales with the tokens (2x to 5x the T=64 estimate): ', $a256 > 2 * $a64 && $a256 < 5 * $a64 ? 'yes' : "no ($a64, $a256)", "\n";
?>
--EXPECT--
T=64 under 32 MB: yes
T=256 scales with the tokens (2x to 5x the T=64 estimate): yes
