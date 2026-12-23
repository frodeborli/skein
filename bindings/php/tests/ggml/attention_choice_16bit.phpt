--TEST--
ggml: attention's measured choice with Float16 and BFloat16 operands (compiler round 12: the choice measured Float32 operands only, and an attention over 16-bit keys and values, a cache's, always ran as the backend's): each of the three implementations in turn gives the attention's values, with q, k and v of one 16-bit type and with Float32 queries over 16-bit keys and values; and measured here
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
// the result's rounding: half a step of the queries' type at 1 (the library computes in Float32 and rounds once), and the backend's own 16-bit arithmetic
$tol = fn(DType $dt) => match ($dt) { DType::Float32 => 1e-3, DType::Float16 => 2e-3, DType::BFloat16 => 1.6e-2 };
$blocks = [];
foreach (Skein\backends()['ggml'] as $dev) {
    if (!str_starts_with($dev, 'ggml-cuda') && !(str_starts_with($dev, 'ggml-vulkan') && getenv('SKEIN_PHPT_VULKAN_KERNELS'))) continue;
    $run = function (DType $qt, DType $kt, int $hq, int $hk, int $t, int $s, int $d, bool $causal) use ($dev, $rnd, $host, $tol) {
        $mk = fn(DType $a, DType $b) => new Graph(['o' => new Attention(new Input('q', $a, [1, $hq, $t, $d]), new Input('k', $b, [1, $hk, $s, $d]), new Input('v', $b, [1, $hk, $s, $d]), causal: $causal)]);
        $in = ['q' => $rnd([1, $hq, $t, $d], 1.0, $qt), 'k' => $rnd([1, $hk, $s, $d], 2.0, $kt), 'v' => $rnd([1, $hk, $s, $d], 3.0, $kt)];
        $g = $mk($qt, $kt);
        $p = new Project(backend: 'ggml', options: ['device' => $dev]);
        $got = $host($p->compute($g, $in)[0]);
        $n = 0; $as = "the backend's attention";
        foreach ($p->stats($g)['plans'] as $pl) { $n = max($n, $pl['backend_info']['gen_kernels'] ?? 0); foreach ($pl['attention_choices'] ?? [] as [$text]) if (preg_match("/the standard library's (\\w+) measured faster/", $text, $mm)) $as = $mm[1]; }
        // the same numbers as Float32 through the reference backend: what the attention of these values is
        $f = fn($x) => (new Cast($x, DType::Float32))->compute();
        $ref = $host((new Project(backend: 'reference'))->compute($mk(DType::Float32, DType::Float32), ['q' => $f($in['q']), 'k' => $f($in['k']), 'v' => $f($in['v'])])[0]);
        $m = 0.0; foreach ($got as $i => $x) $m = max($m, is_nan($x) ? INF : abs($x - $ref[$i]));
        return $as . ($as !== "the backend's attention" && !$n ? ' (but no generated kernel ran)' : '') . ', ' . ($m <= $tol($qt) ? "the attention's values" : "$m from the attention");
    };
    $out = '';
    foreach (['the backend\'s' => '10 100 100', 'flashAttention' => '100 10 50', 'flashDecoding' => '100 50 10'] as $what => $cost) {
        putenv("SKEIN_TEST_ATTENTION_COST=$cost");
        foreach ([[DType::Float16, DType::Float16], [DType::BFloat16, DType::BFloat16], [DType::Float32, DType::Float16], [DType::Float32, DType::BFloat16]] as [$qt, $kt]) {
            foreach (['causal 40 over 40' => [6, 3, 40, 40, 64, true], '33 over 70' => [6, 3, 33, 70, 64, false], 'one query over 97 keys' => [6, 2, 1, 97, 64, false]] as $case => $a)
                $out .= "$what measured fastest, {$qt->name} over {$kt->name}, $case: " . $run($qt, $kt, ...$a) . "\n";
        }
    }
    putenv('SKEIN_TEST_ATTENTION_COST');
    foreach ([DType::Float16, DType::BFloat16] as $dt) $out .= "measured here, {$dt->name}: " . preg_replace('/^.*, /', '', $run($dt, $dt, 6, 3, 40, 40, 64, true)) . "\n";
    $blocks[$out][] = $dev;
}
// (every device with generated kernels the same: printed once; where they differ, each with its devices)
foreach ($blocks as $out => $devs) echo count($blocks) > 1 ? implode(', ', $devs) . ":\n" : '', $out;
?>
--EXPECT--
the backend's measured fastest, Float16 over Float16, causal 40 over 40: the backend's attention, the attention's values
the backend's measured fastest, Float16 over Float16, 33 over 70: the backend's attention, the attention's values
the backend's measured fastest, Float16 over Float16, one query over 97 keys: the backend's attention, the attention's values
the backend's measured fastest, BFloat16 over BFloat16, causal 40 over 40: the backend's attention, the attention's values
the backend's measured fastest, BFloat16 over BFloat16, 33 over 70: the backend's attention, the attention's values
the backend's measured fastest, BFloat16 over BFloat16, one query over 97 keys: the backend's attention, the attention's values
the backend's measured fastest, Float32 over Float16, causal 40 over 40: the backend's attention, the attention's values
the backend's measured fastest, Float32 over Float16, 33 over 70: the backend's attention, the attention's values
the backend's measured fastest, Float32 over Float16, one query over 97 keys: the backend's attention, the attention's values
the backend's measured fastest, Float32 over BFloat16, causal 40 over 40: the backend's attention, the attention's values
the backend's measured fastest, Float32 over BFloat16, 33 over 70: the backend's attention, the attention's values
the backend's measured fastest, Float32 over BFloat16, one query over 97 keys: the backend's attention, the attention's values
flashAttention measured fastest, Float16 over Float16, causal 40 over 40: flashAttention, the attention's values
flashAttention measured fastest, Float16 over Float16, 33 over 70: flashAttention, the attention's values
flashAttention measured fastest, Float16 over Float16, one query over 97 keys: flashAttention, the attention's values
flashAttention measured fastest, BFloat16 over BFloat16, causal 40 over 40: flashAttention, the attention's values
flashAttention measured fastest, BFloat16 over BFloat16, 33 over 70: flashAttention, the attention's values
flashAttention measured fastest, BFloat16 over BFloat16, one query over 97 keys: flashAttention, the attention's values
flashAttention measured fastest, Float32 over Float16, causal 40 over 40: flashAttention, the attention's values
flashAttention measured fastest, Float32 over Float16, 33 over 70: flashAttention, the attention's values
flashAttention measured fastest, Float32 over Float16, one query over 97 keys: flashAttention, the attention's values
flashAttention measured fastest, Float32 over BFloat16, causal 40 over 40: flashAttention, the attention's values
flashAttention measured fastest, Float32 over BFloat16, 33 over 70: flashAttention, the attention's values
flashAttention measured fastest, Float32 over BFloat16, one query over 97 keys: flashAttention, the attention's values
flashDecoding measured fastest, Float16 over Float16, causal 40 over 40: flashAttention, the attention's values
flashDecoding measured fastest, Float16 over Float16, 33 over 70: flashAttention, the attention's values
flashDecoding measured fastest, Float16 over Float16, one query over 97 keys: flashDecoding, the attention's values
flashDecoding measured fastest, BFloat16 over BFloat16, causal 40 over 40: flashAttention, the attention's values
flashDecoding measured fastest, BFloat16 over BFloat16, 33 over 70: flashAttention, the attention's values
flashDecoding measured fastest, BFloat16 over BFloat16, one query over 97 keys: flashDecoding, the attention's values
flashDecoding measured fastest, Float32 over Float16, causal 40 over 40: flashAttention, the attention's values
flashDecoding measured fastest, Float32 over Float16, 33 over 70: flashAttention, the attention's values
flashDecoding measured fastest, Float32 over Float16, one query over 97 keys: flashDecoding, the attention's values
flashDecoding measured fastest, Float32 over BFloat16, causal 40 over 40: flashAttention, the attention's values
flashDecoding measured fastest, Float32 over BFloat16, 33 over 70: flashAttention, the attention's values
flashDecoding measured fastest, Float32 over BFloat16, one query over 97 keys: flashDecoding, the attention's values
measured here, Float16: the attention's values
measured here, BFloat16: the attention's values
