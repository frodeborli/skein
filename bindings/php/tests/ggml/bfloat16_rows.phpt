--TEST--
ggml: BFloat16 rows into a BFloat16 pool or key/value cache (set_rows(), AttentionKv) run through Float32 (round 100: ggml's set_rows asserts on a BFloat16 source and aborted the process: any BFloat16 checkpoint, its caches BFloat16, on ggml)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{AttentionKv, Cast, Graph, Input, Project, SetRows};
function f32(array $shape, int $seed): Buffers\Tensor { mt_srand($seed); $v = []; for ($i = 0; $i < array_product($shape); $i++) $v[] = round(mt_rand() / mt_getrandmax() - 0.5, 2); return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape); }
$zeros = fn(array $shape) => Buffer::fromString(str_repeat("\0", 2 * array_product($shape)))->view(DType::BFloat16, $shape);
$values = fn($t) => (new Cast($t, DType::Float32))->compute()->to(CpuDevice::get())->jsonSerialize();
// set_rows(): BFloat16 rows (a cast in the graph) into a BFloat16 pool
$sr = new Graph(['p' => new SetRows(new Input('p', DType::BFloat16, [4, 3]), new Input('i', DType::Int64, [1]), new Cast(new Input('r', DType::Float32, [1, 3]), DType::BFloat16))]);
// AttentionKv: BFloat16 keys and values written into BFloat16 caches
$I = ['q' => new Input('q', DType::Float32, [1, 1, 256]), 'k' => new Input('k', DType::Float32, [1, 1, 128]), 'v' => new Input('v', DType::Float32, [1, 1, 128]),
    'kc' => new Input('kc', DType::BFloat16, [1, 2, 8, 64]), 'vc' => new Input('vc', DType::BFloat16, [1, 2, 8, 64]), 'pos' => new Input('pos', DType::Int64, [1])];
[$o, $kc, $vc] = array_values((new AttentionKv(new Cast($I['q'], DType::BFloat16), new Cast($I['k'], DType::BFloat16), new Cast($I['v'], DType::BFloat16), $I['kc'], $I['vc'], $I['pos'], 4, 2))->results);
$ag = new Graph(['kc' => $kc, 'vc' => $vc]);
$ain = ['q' => f32([1, 1, 256], 1), 'k' => f32([1, 1, 128], 2), 'v' => f32([1, 1, 128], 3), 'pos' => Buffer::fromString(pack('q', 5))->view(DType::Int64, [1])];
$want = array_map($values, (new Project(backend: 'reference'))->compute($ag, $ain + ['kc' => $zeros([1, 2, 8, 64]), 'vc' => $zeros([1, 2, 8, 64])]));
foreach (Skein\backends()['ggml'] as $d) {
    if (str_starts_with($d, 'ggml-rpc')) continue;
    $p = new Project(backend: 'ggml', options: ['device' => $d]);
    $y = $p->compute($sr, ['p' => $zeros([4, 3]), 'i' => Buffer::fromString(pack('q', 2))->view(DType::Int64, [1]), 'r' => Buffer::fromString(pack('g*', 0.5, -2, 3.25))->view(DType::Float32, [1, 3])])[0];
    $got = array_map($values, $p->compute($ag, $ain + ['kc' => $zeros([1, 2, 8, 64]), 'vc' => $zeros([1, 2, 8, 64])]));
    echo "$d: set_rows ", json_encode($values($y)[2]), ", caches ", $got === $want ? 'as the reference' : 'differ', "\n";
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+: set_rows \[0.5,-2,3.25\], caches as the reference\n?)+
