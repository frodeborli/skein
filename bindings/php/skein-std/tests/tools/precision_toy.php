<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * The precision toys of precision_toy.py on Skein: the same data, init and Adam steps on XLA at matmul precision 'highest', 'high', 'medium' (and the
 * reference backend). Prints the final losses next to PyTorch's (Float32, TF32, bfloat16 autocast).
 * Run: php -d extension=... precision_toy.php <toy.json>
 */
require __DIR__ . '/../../vendor/autoload.php';

use Buffers\{Buffer, DType};
use Skein\Input;
use Skein\train\Adam;
use Skein\{MatMul, Mean, Tanh};

$d = json_decode(file_get_contents($argv[1]), true);
$t = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
[$N, $F] = [$d['N'], $d['F']];
$p = [];
foreach ($d['shapes'] as $k => $sh) $p[$k] = new Input($k, DType::Float32, $sh);
$x = new Input('X', DType::Float32, [$N, $F]); $y = new Input('y', DType::Float32, [$N, 1]);
$x2 = new Input('X2', DType::Float32, [$N, 64]); $y2 = new Input('y2', DType::Float32, [$N, 1]);
$e1 = new MatMul($x, $p['w']) + $p['b'] - $y;
$l1 = new Mean($e1 * $e1);
$e2 = new MatMul(new Tanh(new MatMul($x2, $p['w1']) + $p['b1']), $p['w2']) + $p['b2'] - $y2;
$l2 = new Mean($e2 * $e2);
$data = ['X' => $t($d['X'], [$N, $F]), 'y' => $t($d['y'], [$N, 1]), 'X2' => $t($d['X2'], [$N, 64]), 'y2' => $t($d['y2'], [$N, 1])];
foreach ($d['torch'] as $m => $r) printf("torch %-8s regression %.3e  mlp %.4e\n", $m, end($r['regression']), end($r['mlp']));
foreach (['reference' => ['reference', []], 'highest' => ['pjrt', ['matmul_precision' => 'highest']], 'high' => ['pjrt', ['matmul_precision' => 'high']], 'medium' => ['pjrt', ['matmul_precision' => 'medium']]] as $label => [$be, $o]) {
    $final = [];
    foreach ($d['cases'] as $case => [$names, $lr, $steps]) {
        $opt = new Adam($lr);
        $pp = array_intersect_key($p, array_flip($names));
        $opt->project = new Skein\Project(backend: $be, options: $o);
        $g = $opt->graph($case === 'regression' ? $l1 : $l2, $pp);
        $vals = []; foreach ($names as $k) $vals[$k] = $t($d['init'][$k], $d['shapes'][$k]);
        $st = $opt->state($vals);
        for ($s = 0; $s < $steps; $s++) $loss = $opt->step($g, $vals, $st, $s + 1, array_intersect_key($data, $g->inputs))->value;
        $final[$case] = $loss;
    }
    printf("skein %-8s regression %.3e  mlp %.4e\n", $label, $final['regression'], $final['mlp']);
}
