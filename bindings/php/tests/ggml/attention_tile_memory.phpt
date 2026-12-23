--TEST--
ggml: a loop over tiles whose last tile is shorter reuses the full tiles' arrays in the group's memory (compiler round 13): flashAttention in tiles of 32 at 126, 127 and 191 tokens (a last tile of 30 or 31) passed the 48 KiB a group has by 512 bytes and ran as 21 small kernels, 1.4 ms where 124 tokens took 80 us; and an implementation the attention's measurement has no kernel for is named in the plan with why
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
    $run = function (array $heads, int $t, int $s, bool $causal) use ($dev, $rnd, $host) {
        [$hq, $hk, $d] = $heads;
        $dt = DType::Float32;
        $g = new Graph(['o' => new Attention(new Input('q', $dt, [1, $hq, $t, $d]), new Input('k', $dt, [1, $hk, $s, $d]), new Input('v', $dt, [1, $hk, $s, $d]), causal: $causal)]);
        $in = ['q' => $rnd([1, $hq, $t, $d], 1.0, $dt), 'k' => $rnd([1, $hk, $s, $d], 2.0, $dt), 'v' => $rnd([1, $hk, $s, $d], 3.0, $dt)];
        $p = new Project(backend: 'ggml', options: ['device' => $dev]);
        $got = $host($p->compute($g, $in)[0]);
        $as = "the backend's attention"; $kernels = 0; $declined = [];
        foreach ($p->stats($g)['plans'] ?? [] as $pl) {
            foreach ($pl['attention_choices'] ?? [] as [$text]) if (preg_match("/the standard library's (\\w+) measured faster/", $text, $mm)) $as = $mm[1];
            foreach ($pl['kernels_declined'] ?? [] as [$text]) $declined[] = $text;
            $kernels += $pl['backend_info']['gen_kernels'] ?? 0;
        }
        $ref = $host((new Project(backend: 'reference'))->compute($g, $in)[0]);
        $m = 0.0; foreach ($got as $i => $x) $m = max($m, is_nan($x) ? INF : abs($x - $ref[$i]));
        return [$as, $kernels, $declined, $m <= 1e-3 ? "the attention's values" : "$m from the attention"];
    };
    $out = '';
    // the library's tiles of 32, the last tile shorter: one kernel at every length, also where the last tile is of 30 or 31
    putenv('SKEIN_TEST_ATTENTION_COST=100 10 50 0 1');
    foreach (['causal 124 over 124' => [124, 124, true], 'causal 126 over 126' => [126, 126, true], 'causal 127 over 127' => [127, 127, true], 'causal 191 over 191' => [191, 191, true], '95 over 127' => [95, 127, false]] as $case => $a) {
        [$as, $kernels, $declined, $values] = $run([16, 8, 128], ...$a);
        $mem = array_filter($declined, fn($w) => str_contains($w, 'shared memory'));
        $out .= "tiles of 32, $case: $as, " . ($kernels === 1 ? 'one kernel' : "$kernels kernels") . ', ' . ($mem ? 'REFUSED: ' . implode('; ', $mem) : 'none refused for its memory') . ", $values\n";
    }
    putenv('SKEIN_TEST_ATTENTION_COST');
    // measured here, heads of 320: a tile of 20 x 320 is held twice, more than a group has; the plan says which implementation has no kernel and why
    [$as, , $declined, $values] = $run([4, 2, 320], 40, 40, true);
    $said = 'NOT SAID: ' . json_encode($declined);
    foreach ($declined as $w) if (preg_match("/^attention on ggml: the standard library's flashAttention had no kernel of its own when this attention's implementations were measured: generated kernel \\w+ \\(.*\\) on ggml: a generated kernel: it needs \\d+ bytes of shared memory a group, \\S+ has \\d+$/", $w)) $said = 'the plan names flashAttention as without a kernel of its own, for the shared memory its group needs';
    $out .= "heads of 320, measured here: $as, $said, $values\n";
    // the library's function with key tiles of 48 at 116 tokens: the last tile of 20 keys is under half a full one, and takes the full tiles' arrays all the same
    $dt = DType::Float32;
    $in = ['q' => $rnd([4, 116, 128], 1.0, $dt), 'k' => $rnd([2, 116, 128], 2.0, $dt), 'v' => $rnd([2, 116, 128], 3.0, $dt)];
    $ins = ['q' => new Input('q', $dt, [4, 116, 128]), 'k' => new Input('k', $dt, [2, 116, 128]), 'v' => new Input('v', $dt, [2, 116, 128])];
    $b = Skein\lang\build('<test>', $ins, "skein 1;\n(q: f32[hq, t, d], k: f32[hk, s, d], v: f32[hk, s, dv]) => flashAttention(q, k, v, causal: true, qtile: 32, ktile: 48)\n", ['kernels' => true]);
    $g = new Graph(['o' => is_array($b['outputs']) ? array_values($b['outputs'])[0] : $b['outputs']]);
    $p = new Project(backend: 'ggml', options: ['device' => $dev]);
    $got = array_merge(...array_merge(...$p->compute($g, $in)[0]->to(CpuDevice::get())->jsonSerialize()));
    $kernels = 0; $mem = [];
    foreach ($p->stats($g)['plans'] ?? [] as $pl) { $kernels += $pl['backend_info']['gen_kernels'] ?? 0; foreach ($pl['kernels_declined'] ?? [] as [$text]) if (str_contains($text, 'shared memory')) $mem[] = $text; }
    $r4 = fn($x) => (new Skein\Reshape($x, [1, ...$x->shape]))->compute();
    $ga = new Graph(['o' => new Attention(new Input('q', $dt, [1, 4, 116, 128]), new Input('k', $dt, [1, 2, 116, 128]), new Input('v', $dt, [1, 2, 116, 128]), causal: true)]);
    $ref = $host((new Project(backend: 'reference'))->compute($ga, ['q' => $r4($in['q']), 'k' => $r4($in['k']), 'v' => $r4($in['v'])])[0]);
    $m = 0.0; foreach ($got as $i => $x) $m = max($m, is_nan($x) ? INF : abs($x - $ref[$i]));
    $out .= 'key tiles of 48, causal 116 over 116: ' . ($kernels === 1 ? 'one kernel' : "$kernels kernels") . ', ' . ($mem ? 'REFUSED: ' . implode('; ', $mem) : 'none refused for its memory') . ', ' . ($m <= 1e-3 ? "the attention's values" : "$m from the attention") . "\n";
    $blocks[$out][] = $dev;
}
// (every device with generated kernels the same: printed once; where they differ, each with its devices)
foreach ($blocks as $out => $devs) echo count($blocks) > 1 ? implode(', ', $devs) . ":\n" : '', $out;
?>
--EXPECT--
tiles of 32, causal 124 over 124: flashAttention, one kernel, none refused for its memory, the attention's values
tiles of 32, causal 126 over 126: flashAttention, one kernel, none refused for its memory, the attention's values
tiles of 32, causal 127 over 127: flashAttention, one kernel, none refused for its memory, the attention's values
tiles of 32, causal 191 over 191: flashAttention, one kernel, none refused for its memory, the attention's values
tiles of 32, 95 over 127: flashAttention, one kernel, none refused for its memory, the attention's values
heads of 320, measured here: the backend's attention, the plan names flashAttention as without a kernel of its own, for the shared memory its group needs, the attention's values
key tiles of 48, causal 116 over 116: one kernel, none refused for its memory, the attention's values
