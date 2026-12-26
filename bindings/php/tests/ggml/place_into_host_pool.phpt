--TEST--
ggml-cuda (cleanup): a placement report given host memory for a pool the run writes into (a destination that is the input's tensor: a Generator's sizing probe, before its pools exist on the card) lays the card's set_rows out in place, as the run with its pool on the card does: the stage's activations are the rows' and not a copy of the pool. Before, only a stage on the host wrote it in place, and the card's stage counted a pool-sized result (qwen3_5-tiny at 16 slots: +0.5 MB on a 5.4 MB piece of 64 tokens)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=-1
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, SetRows};
$S = 4096; $D = 1024;   // (a pool of 16 MiB)
$g = new Graph(['p' => new SetRows(new Input('p', DType::Float32, [$S, $D]), new Input('i', DType::Int64, [1]), new Input('r', DType::Float32, [1, $D]))]);
$in = fn($pool) => ['p' => $pool, 'i' => Buffer::fromString(pack('q', 3))->view(DType::Int64, [1]), 'r' => (new Buffer(4 * $D))->view(DType::Float32, [1, $D])];
$acts = function ($pool) use ($g, $in) {
    $p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0']]);
    $p->add($g);
    $a = 0;
    foreach ($p->placement($g, $in($pool), ['p' => $pool])['stages'] as $s) if ($s['target'] === 'ggml:ggml-cuda:0') $a += $s['activations'];
    return $a;
};
$host = (new Buffer(4 * $S * $D))->view(DType::Float32, [$S, $D]);
$card = $host->to(new Skein\ggml\Device('ggml-cuda:0'));
$h = $acts($host); $c = $acts($card);
echo "the pool on the card: written in place (activations under 1 MiB): ", $c < (1 << 20) ? 'yes' : "no ($c)", "\n";
echo "host memory given for it: written in place on the card too: ", $h < (1 << 20) ? 'yes' : "no ($h)", "\n";
?>
--EXPECT--
the pool on the card: written in place (activations under 1 MiB): yes
host memory given for it: written in place on the card too: yes
