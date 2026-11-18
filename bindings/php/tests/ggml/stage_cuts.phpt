--TEST--
ggml: what a placement never hands over between stages, and where it puts a pool's write. A Bool value read in two stages is computed again by the later one (ggml has no Bool to hand over: placement failed with "No target ... can run 'equal'", and a stage would have to output it); the support of a step that reads one is asked with it. A slot pool is read and written in one stage: its write (set_rows: a result nothing reads) and the rows it writes are planned with the layer that made them, not after everything, and no stage ends between the pool's first read and its write (it was read in the first stage and written in the last: "a cache from another device"). Through the pipeline (a batch axis: B=1, B=2) and the stages run one after another (no batch axis)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip');
$d = Skein\backends()['ggml'] ?? [];
if (count($d) < 2) die('skip needs the ggml plugin with two devices'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Add, Less, MatMul, Maximum, Mul, SetRows, Sigmoid, Take, Tanh, Where};

$devs = Skein\backends()['ggml'];
$d0 = $devs[0]; $d1 = $devs[1];
$n = 32;
$F = fn(array $v, array $shape) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape);
$m = $F(array_map(fn($i) => sin($i * 0.37) / 8, range(0, $n * $n - 1)), [$n, $n]);
$rowsOf = fn(int $B, int $k = 0) => $F(array_map(fn($i) => cos($i * 0.1 + $k), range(0, $B * $n - 1)), [$B, $n]);
$host = fn($t) => array_values(unpack('g*', $t->to(Buffers\CpuDevice::get())->buffer->toString()));
$close = function (array $a, array $b) { $d = 0; foreach ($a as $i => $v) $d = max($d, abs($v - $b[$i])); return $d < 2e-3 ? 'as on one device' : "differs by $d"; };

foreach (['batch', 'fixed'] as $kind) {
    $B = $kind === 'batch' ? 'batch' : 2;
    $x = new Input('x', DType::Float32, [$B, $n]);
    $mask = new Less($x, 0.25);                                              // a Bool value, read in both stages
    $h = new Where($mask, $x, 0.0);
    if ($kind === 'batch') {                                             // a slot pool read at the start of stage 0 and written with its rows
        $pool = new Input('pool', DType::Float32, [4, $n]);
        $slots = new Input('slots', DType::Int64, ['batch']);
        $h = new Add($h, new Take($pool, $slots, 0));
    }
    $a = new Tanh(new MatMul($h, $m));                                           // stage 0 (tanh)
    $b = new Sigmoid(new Where($mask, new Maximum(new MatMul($a, $m), -1.0), 1.0));      // stage 1 (maximum, sigmoid)
    $outs = ['a' => $a, 'b' => $b];
    if ($kind === 'batch') $outs['out.pool'] = new SetRows($pool, $slots, new Mul($a, 2.0));
    $g = new Graph($outs);
    $one = new Project(backend: 'ggml', options: ['device' => $d0]);
    $two = new Project(backend: 'auto', options: ['devices' => ["ggml:$d0", "ggml:$d1"], 'placement' => 'pipeline', 'pins' => ['tanh' => "ggml:$d0", 'maximum' => "ggml:$d1", 'sigmoid' => "ggml:$d1"], 'async_min_ns' => 0]);
    foreach ($kind === 'batch' ? [1, 2] : [2] as $rows) {
        $in = ['x' => $rowsOf($rows, $rows)];
        if ($kind === 'batch') { $in['pool'] = $F(array_map(fn($i) => 0.01 * $i, range(0, 4 * $n - 1)), [4, $n]); $in['slots'] = Buffer::fromString(pack('q*', ...range(1, $rows)))->view(DType::Int64, [$rows]); }
        if ($kind === 'batch') {
            $pl = $two->placement($g, $in);
            echo "$kind: ", count($pl['stages']), " stages; the pool on ", $pl['inputs']['pool']['device'] === $d0 ? 'the first' : $pl['inputs']['pool']['device'], "\n";
            $in['pool'] = $in['pool']->to(new Skein\ggml\Device($d0));
        }
        $run = function (Project $p, array $in) use ($g, $kind, $rows, $n, $F) {   // (a pool is written into its destination: the batched form)
            if ($kind !== 'batch') return @$p->compute($g, $in);   // (the stages-one-after-another path warns where a pinned stage is the CPU)
            $into = ['a' => $F(array_fill(0, $rows * $n, 0.0), [$rows, $n]), 'b' => $F(array_fill(0, $rows * $n, 0.0), [$rows, $n]), 'out.pool' => $in['pool']];
            $p->computeInto($g, $into, $in);
            return $into;
        };
        $p1 = $F(array_map(fn($i) => 0.01 * $i, range(0, 4 * $n - 1)), [4, $n]);
        $want = $run($one, $kind === 'batch' ? ['x' => $in['x'], 'pool' => $p1->to(new Skein\ggml\Device($d0)), 'slots' => $in['slots']] : $in);
        $got = $run($two, $in);
        echo "$kind B=$rows: ", implode(', ', array_map(fn($k) => $close($host($got[$k]), $host($want[$k])), array_keys($got))), "\n";
    }
}
?>
--EXPECT--
batch: 2 stages; the pool on the first
batch B=1: as on one device, as on one device, as on one device
batch: 2 stages; the pool on the first
batch B=2: as on one device, as on one device, as on one device
fixed B=2: as on one device, as on one device
