--TEST--
ggml: a plan run with different cache tensors in turn writes each in place (the views of a rebound cache follow it; they kept the address of the first one)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Graph, Input, Project};
use Skein\{AttentionKv, Contiguous};
function f32(array $shape, int $seed): Buffers\Tensor { mt_srand($seed); $v = []; for ($i = 0; $i < array_product($shape); $i++) $v[] = mt_rand() / mt_getrandmax() - 0.5; return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape); }
$I = ['q' => new Input('q', DType::Float32, [1, 1, 256]), 'k' => new Input('k', DType::Float32, [1, 1, 128]), 'v' => new Input('v', DType::Float32, [1, 1, 128]),
    'kc' => new Input('kc', DType::Float32, [1, 2, 8, 64]), 'vc' => new Input('vc', DType::Float32, [1, 2, 8, 64]), 'pos' => new Input('pos', DType::Int64, [1])];
[$o, $kc, $vc] = array_values((new AttentionKv($I['q'], $I['k'], $I['v'], $I['kc'], $I['vc'], $I['pos'], 4, 2))->results);
$g = new Graph(['o' => $o, 'kc' => $kc, 'vc' => $vc]);
foreach (Skein\backends()['ggml'] as $name) {
    $d = new Skein\ggml\Device($name);
    $gp = new Project(backend: 'ggml', options: ['device' => $name]);
    $caches = [[f32([1, 2, 8, 64], 1)->to($d), f32([1, 2, 8, 64], 2)->to($d)], [f32([1, 2, 8, 64], 3)->to($d), f32([1, 2, 8, 64], 4)->to($d)]];
    $host = [[f32([1, 2, 8, 64], 1), f32([1, 2, 8, 64], 2)], [f32([1, 2, 8, 64], 3), f32([1, 2, 8, 64], 4)]];
    $bad = 0;
    foreach ([0, 1, 0, 1] as $step => $which) {
        $in = ['q' => f32([1, 1, 256], 10 + $step), 'k' => f32([1, 1, 128], 20 + $step), 'v' => f32([1, 1, 128], 30 + $step), 'pos' => Buffer::fromString(pack('q', $step))->view(DType::Int64, [1])];
        $want = (new Project(backend: 'reference'))->compute($g, $in + ['kc' => $host[$which][0], 'vc' => $host[$which][1]]);
        $host[$which] = [$want[1], $want[2]];
        $out = Buffer::fromString(str_repeat("\0", 1024))->view(DType::Float32, [1, 1, 256]);
        $gp->computeInto($g, ['o' => $out, 'kc' => $caches[$which][0], 'vc' => $caches[$which][1]], $in + ['kc' => $caches[$which][0], 'vc' => $caches[$which][1]]);
        $back = fn($t) => array_values(unpack('g*', $t->to(CpuDevice::get())->buffer->toString()));
        $err = 0.0;
        foreach ([[$out, $want[0]], [$caches[$which][0], $want[1]], [$caches[$which][1], $want[2]]] as [$a, $b]) {
            $x = $back($a); $y = array_values(unpack('g*', (new Contiguous($b))->compute()->buffer->toString()));
            foreach ($x as $j => $v) $err = max($err, abs($v - $y[$j]));
        }
        if ($err > 1e-3) { $bad++; echo "$name step $step (caches $which): differs by $err\n"; }
    }
    echo "$name: ", $bad ? "$bad steps wrong" : "every step as the reference", "\n";
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+: every step as the reference\n?)+
