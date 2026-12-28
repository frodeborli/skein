--TEST--
ggml-cuda (compiler 4): the fusion of a small transformer's training step (two pre-norm blocks, GELU MLPs, AdamW, BFloat16 autocast) does not regress: with fusion's measurements, at least 5 of its groups stay generated kernels (the bias and residual adds, add + GELU), and with every claimed group formed (SKEIN_FUSE_MEASURE=0) 7. With 07632e97's weight gradient made in the weight's layout (g^T a), the products read the gradient transposed: its BFloat16 copies and the kernels around them were slower, and fusion's measurements kept 2 (SkeinApp's speed.php 18.0 -> 19.1 ms, its adds alone 24 -> 48 a step)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0');
if (!is_file(__DIR__ . '/../../skein-std/vendor/autoload.php') && !getenv('SKEIN_STD')) die('skip needs skein-std'); ?>
--INI--
memory_limit=4G
--ENV--
SKEIN_FUSE=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require getenv('SKEIN_STD') ? getenv('SKEIN_STD') . '/vendor/autoload.php' : __DIR__ . '/../../skein-std/vendor/autoload.php';
use Buffers\{Buffer, DType};
use Skein\{CrossEntropy, Expression, Input};
use Skein\nn\{LayerNorm, Linear, TransformerBlock};
use Skein\train\{AdamW, Trainer};
final class Net extends Expression {
    public Linear $inp; public array $blocks = []; public LayerNorm $ln; public Linear $head;
    public function __construct(Expression $x) {
        $this->inp = new Linear(32, 128, $x, name: 'inp');
        $h = $this->inp;
        for ($i = 0; $i < 2; $i++) $h = $this->blocks[] = new TransformerBlock(128, 2, $h, hidden: 512, causal: true, activation: 'gelu', name: "blocks.$i");
        $this->ln = new LayerNorm(128, $h, name: 'ln');
        $this->head = new Linear(128, 64, $this->ln, name: 'head');
        parent::__construct($this->head);
    }
}
Skein\seed(1); mt_srand(1);
$x = Buffer::fromString(pack('g*', ...array_map(fn() => mt_rand() / mt_getrandmax() - 0.5, range(1, 8 * 64 * 32))))->view(DType::Float32, [8, 64, 32]);
$y = Buffer::fromString(pack('q*', ...array_map(fn() => mt_rand(0, 63), range(1, 8 * 64))))->view(DType::Int64, [8, 64]);
foreach (['1' => 5, '0' => 7] as $measure => $want) {
    putenv("SKEIN_FUSE_MEASURE=$measure");
    $t = new Trainer(new Net(new Input('x', DType::Float32, [8, 64, 32])), loss: fn($o, $b) => new CrossEntropy($o, $b['y']), optimizer: new AdamW(lr: 1e-4), devices: ['ggml:ggml-cuda:0']);
    $t->step(['x' => $x, 'y' => $y]);
    $g = (fn() => end($this->graphs))->call($t);
    $st = $t->project->stats($g); $gen = 0;
    array_walk_recursive($st, function ($v, $k) use (&$gen) { if ($k === 'gen_kernels') $gen += $v; });
    echo $measure ? 'measured' : 'every group formed', ': ', $gen >= $want ? "at least $want generated kernels" : "$gen generated kernels, fewer than $want", "\n";
}
putenv('SKEIN_FUSE_MEASURE');
?>
--EXPECT--
measured: at least 5 generated kernels
every group formed: at least 7 generated kernels
