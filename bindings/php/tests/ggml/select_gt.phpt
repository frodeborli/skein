--TEST--
ggml-cuda (widen round 14): max(x, 0) and max(x, c) with their gradients (ReLU's, made of where() of step(b - a)), and where(less(a, b), ..) of full tensors, run as one select kernel that takes the difference and compares it as step() does: the reference's values (NaN, infinities and ties included; zeros by value) and the bits of the plan without it (SKEIN_GGML_NO_SELECT_GT=1), fewer nodes than that plan
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Less, Maximum, Mul, Project, Sum, Where};
$n = 3 * 65536;
$vals = [];
mt_srand(5);
for ($i = 0; $i < $n; $i++) $vals[] = match ($i % 97) { 0 => NAN, 1 => INF, 2 => -INF, 3 => 0.0, 4 => -0.0, 5 => 0.5, default => (mt_rand() / mt_getrandmax() - 0.5) * 4 };
$x = Buffer::fromString(pack('g*', ...$vals))->view(DType::Float32, [3, 256, 256]);
$r = Buffer::fromString(pack('g*', ...array_map(fn($i) => (mt_rand() / mt_getrandmax() - 0.5), range(1, $n))))->view(DType::Float32, [3, 256, 256]);
$X = new Input('x', DType::Float32, [3, 256, 256]); $R = new Input('r', DType::Float32, [3, 256, 256]);
$cases = [
    'relu and its gradient' => fn() => ['y' => new Maximum($X, 0.0)] + Skein\grad(new Sum(new Mul(new Maximum($X, 0.0), $R)), ['dx' => $X]),
    'max(x, 0.5) and its gradient' => fn() => ['y' => new Maximum($X, 0.5)] + Skein\grad(new Sum(new Mul(new Maximum($X, 0.5), $R)), ['dx' => $X]),
    'where(less(x, r), r, x)' => fn() => ['y' => new Where(new Less($X, $R), $R, $X)],
];
$bits = fn(array $ts) => array_map(fn($t) => ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->buffer->toString(), $ts);
foreach ($cases as $name => $make) {
    $g = new Graph($make());
    $want = $bits((new Project(backend: 'reference'))->compute($g, ['x' => $x, 'r' => $r]));
    $run = function (bool $off) use ($g, $x, $r, $bits) {
        putenv($off ? 'SKEIN_GGML_NO_SELECT_GT=1' : 'SKEIN_GGML_NO_SELECT_GT');
        $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
        return [$bits($p->compute($g, ['x' => $x, 'r' => $r])), $p->stats($g)['plans'][0]['backend_info']['nodes'] ?? 0];
    };
    [$got, $nodes] = $run(false);
    [$off, $nodes_off] = $run(true);
    putenv('SKEIN_GGML_NO_SELECT_GT');
    $bad = [];
    /* (against the reference by value: max(-0, 0) is -0 on ggml either way, +0 in the reference; the bits are compared with the plan without the kernel) */
    $same = fn($a, $b) => array_map(fn($x, $y) => (is_nan($x) && is_nan($y)) || $x == $y, unpack('g*', $a), unpack('g*', $b));
    foreach ($want as $k => $w) if (in_array(false, $same($got[$k], $w), true)) $bad[] = "result $k not the reference's";
    if ($got !== $off) $bad[] = 'not the values without the kernel';
    if (!($nodes < $nodes_off)) $bad[] = "$nodes nodes, without the kernel $nodes_off";
    echo "$name: ", $bad ? implode(', ', $bad) : 'one select, the reference\'s values', "\n";
}
?>
--EXPECT--
relu and its gradient: one select, the reference's values
max(x, 0.5) and its gradient: one select, the reference's values
where(less(x, r), r, x): one select, the reference's values
