--TEST--
ggml: flashAttention's tiles are measured too (compiler round 12): the library's tiles of 32 with a shorter last tile against the tile that divides the length (25 for 100 or 500: 16 to 22% slower on CUDA). With the answer given, each gives the attention's values at lengths that end in a short tile, also where the tiles of 32 are no single kernel (126); and measured here
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda') || (str_starts_with($d, 'ggml-vulkan') && getenv('SKEIN_PHPT_VULKAN_KERNELS'))) $c = true; if (!$c) die('skip needs a device with generated kernels'); ?>
--ENV--
SKEIN_PROFILE=none
SKEIN_KERNEL_NOCACHE=1
SKEIN_VULKAN_KERNELS=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Attention, Cast};
$rnd = function (array $sh, float $z, DType $dt) { $v = []; for ($i = 0; $i < array_product($sh); $i++) $v[] = sin($i * 0.731 + $z) * cos($i * 0.013 * $z); return (new Cast(Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh), $dt))->compute(); };
$host = fn($x) => array_merge(...array_merge(...$x->to(CpuDevice::get())->jsonSerialize()[0]));
$blocks = [];
foreach (Skein\backends()['ggml'] as $dev) {
    if (!str_starts_with($dev, 'ggml-cuda') && !(str_starts_with($dev, 'ggml-vulkan') && getenv('SKEIN_PHPT_VULKAN_KERNELS'))) continue;
    $run = function (DType $dt, int $t, int $s, bool $causal) use ($dev, $rnd, $host) {
        [$hq, $hk, $d] = [4, 2, 64];
        $mk = fn(DType $a) => new Graph(['o' => new Attention(new Input('q', $a, [1, $hq, $t, $d]), new Input('k', $a, [1, $hk, $s, $d]), new Input('v', $a, [1, $hk, $s, $d]), causal: $causal)]);
        $in = ['q' => $rnd([1, $hq, $t, $d], 1.0, $dt), 'k' => $rnd([1, $hk, $s, $d], 2.0, $dt), 'v' => $rnd([1, $hk, $s, $d], 3.0, $dt)];
        $g = $mk($dt);
        $p = new Project(backend: 'ggml', options: ['device' => $dev]);
        $got = $host($p->compute($g, $in)[0]);
        $as = "the backend's attention";
        foreach ($p->stats($g)['plans'] ?? [] as $pl) foreach ($pl['attention_choices'] ?? [] as [$text]) if (preg_match("/the standard library's (\\w+) measured faster/", $text, $mm)) $as = $mm[1];
        $f = fn($x) => (new Cast($x, DType::Float32))->compute();
        $ref = $host((new Project(backend: 'reference'))->compute($mk(DType::Float32), ['q' => $f($in['q']), 'k' => $f($in['k']), 'v' => $f($in['v'])])[0]);
        $m = 0.0; foreach ($got as $i => $x) $m = max($m, is_nan($x) ? INF : abs($x - $ref[$i]));
        return [$as, $m <= ($dt === DType::Float16 ? 2e-3 : 1e-3) ? "the attention's values" : "$m from the attention"];
    };
    $out = '';
    foreach (['the dividing tile' => '100 10 50 0 0', 'tiles of 32' => '100 10 50 0 1'] as $what => $cost) {
        putenv("SKEIN_TEST_ATTENTION_COST=$cost");
        foreach ([DType::Float32, DType::Float16] as $dt)
            foreach (['causal 100 over 100' => [100, 100, true], '70 over 200' => [70, 200, false], 'causal 126 over 126' => [126, 126, true], '40 over 40' => [40, 40, false]] as $case => $a)
                $out .= "flashAttention with $what, {$dt->name}, $case: " . implode(', ', array_slice($run($dt, ...$a), $dt === DType::Float16 ? 1 : 0)) . "\n";   // (Float16: the matrix units' copies may leave the short tile's kernel no room, then the backend's runs)
    }
    putenv('SKEIN_TEST_ATTENTION_COST');
    foreach ([[100, 100, true], [126, 126, true]] as $a) $out .= "measured here, $a[0] over $a[1]: " . $run(DType::Float16, ...$a)[1] . "\n";
    $blocks[$out][] = $dev;
}
// (every device with generated kernels the same: printed once; where they differ, each with its devices)
foreach ($blocks as $out => $devs) echo count($blocks) > 1 ? implode(', ', $devs) . ":\n" : '', $out;
?>
--EXPECT--
flashAttention with the dividing tile, Float32, causal 100 over 100: flashAttention, the attention's values
flashAttention with the dividing tile, Float32, 70 over 200: flashAttention, the attention's values
flashAttention with the dividing tile, Float32, causal 126 over 126: flashAttention, the attention's values
flashAttention with the dividing tile, Float32, 40 over 40: flashAttention, the attention's values
flashAttention with the dividing tile, Float16, causal 100 over 100: the attention's values
flashAttention with the dividing tile, Float16, 70 over 200: the attention's values
flashAttention with the dividing tile, Float16, causal 126 over 126: the attention's values
flashAttention with the dividing tile, Float16, 40 over 40: the attention's values
flashAttention with tiles of 32, Float32, causal 100 over 100: flashAttention, the attention's values
flashAttention with tiles of 32, Float32, 70 over 200: flashAttention, the attention's values
flashAttention with tiles of 32, Float32, causal 126 over 126: flashAttention, the attention's values
flashAttention with tiles of 32, Float32, 40 over 40: flashAttention, the attention's values
flashAttention with tiles of 32, Float16, causal 100 over 100: the attention's values
flashAttention with tiles of 32, Float16, 70 over 200: the attention's values
flashAttention with tiles of 32, Float16, causal 126 over 126: the attention's values
flashAttention with tiles of 32, Float16, 40 over 40: the attention's values
measured here, 100 over 100: the attention's values
measured here, 126 over 126: the attention's values
