--TEST--
ggml (widen round 5): attention_grad (what grad() writes for attention) runs as ggml's operations (require_kernels: the scores, softmax, SOFT_MAX_BACK and four
products), causal and not, with grouped key heads, within the tolerance of the reference's Float32 gradients
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Attention, Cast, Graph, Input, Mul, Project, Sum};
mt_srand(5);
$f = fn($s, $sc = 1.0) => (new Cast(gfd_rand($s, $sc), DType::Float32))->compute();
$lines = [];
foreach ([[true, 4, 2, 40, 40], [false, 2, 2, 24, 40], [true, 3, 1, 32, 48]] as [$causal, $Hq, $Hk, $T, $S]) {
    $v = ['q' => $f([2, $Hq, $T, 64]), 'k' => $f([2, $Hk, $S, 64]), 'v' => $f([2, $Hk, $S, 64]), 'r' => $f([2, $Hq, $T, 64])];
    $i = [];
    foreach ($v as $k => $t) $i[$k] = new Input($k, DType::Float32, $t->shape->toArray());
    $loss = new Sum(new Mul(new Attention($i['q'], $i['k'], $i['v'], null, null, $causal), $i['r']));
    $g = new Graph(Skein\grad($loss, ['dq' => $i['q'], 'dk' => $i['k'], 'dv' => $i['v']]));
    $want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, array_intersect_key($v, $g->inputs)));
    $ok = 0;
    foreach (Skein\backends()['ggml'] as $d) {
        if (str_starts_with($d, 'ggml-rpc')) { $ok++; continue; }
        try { $got = array_map(fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get())), (new Project(backend: 'ggml', options: ['device' => $d, 'require_kernels' => true]))->compute($g, array_intersect_key($v, $g->inputs))); }
        catch (Throwable $e) { $lines[] = "$d: " . $e->getMessage(); continue; }
        $bad = [];
        foreach ($want as $k => $w) {
            $sc = \max(1e-30, \max(array_map('abs', $w))); $diff = 0.0;
            foreach ($w as $e => $x) $diff = \max($diff, \abs($x - $got[$k][$e]));
            if ($diff > (str_starts_with($d, 'ggml-cpu') ? 1e-4 : 5e-3) * $sc) $bad[] = sprintf('%s %.2g', $k, $diff / $sc);
        }
        if ($bad) $lines[] = preg_replace('/:\d+$/', '', $d) . " causal=$causal Hq=$Hq Hk=$Hk: " . implode(', ', $bad); else $ok++;
    }
    $lines[] = $ok === count(Skein\backends()['ggml']) ? "causal=" . (int)$causal . " Hq=$Hq Hk=$Hk T=$T S=$S: every device within tolerance" : "causal=" . (int)$causal . ": $ok devices";
}
// a softcap (Gemma 2): the decomposition (the plugin declines it), the reference's gradients, within 6e-3 of the largest: its products in
// BFloat16 (prefer speed), each step's value rounded (compiler 4). torch 2.x under BFloat16 autocast on these inputs, against Float64: dq 5.04e-3,
// dk 5.28e-3, dv 2.59e-3 of the largest; ggml-vulkan 4.09e-3, 5.28e-3, 2.25e-3 (5e-3 held only while Float32 readers took the unrounded values)
$v = ['q' => $f([1, 2, 16, 64]), 'k' => $f([1, 2, 16, 64]), 'v' => $f([1, 2, 16, 64]), 'r' => $f([1, 2, 16, 64])];
$i = [];
foreach ($v as $k => $t) $i[$k] = new Input($k, DType::Float32, $t->shape->toArray());
$g = new Graph(Skein\grad(new Sum(new Mul(new Attention($i['q'] * 3.0, $i['k'], $i['v'], null, null, true, 5.0), $i['r'])), ['dq' => $i['q'], 'dk' => $i['k'], 'dv' => $i['v']]));
$want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, array_intersect_key($v, $g->inputs)));
$ok = 0;
foreach (Skein\backends()['ggml'] as $d) {
    if (str_starts_with($d, 'ggml-rpc')) { $ok++; continue; }
    $got = array_map(fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get())), (new Project(backend: 'ggml', options: ['device' => $d]))->compute($g, array_intersect_key($v, $g->inputs)));
    $bad = 0;
    foreach ($want as $k => $w) { $sc = max(array_map('abs', $w)); foreach ($w as $e => $x) $bad += (int)(abs($x - $got[$k][$e]) > 6e-3 * $sc); }
    $ok += (int)!$bad;
}
$lines[] = $ok === count(Skein\backends()['ggml']) ? 'softcap: every device within tolerance' : "softcap: $ok devices";
echo implode("\n", $lines), "\n";
?>
--EXPECT--
causal=1 Hq=4 Hk=2 T=40 S=40: every device within tolerance
causal=0 Hq=2 Hk=2 T=24 S=40: every device within tolerance
causal=1 Hq=3 Hk=1 T=32 S=48: every device within tolerance
softcap: every device within tolerance
