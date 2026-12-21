--TEST--
ggml-cuda: attention chooses its implementation by measurement on the target (compiler round 4): the backend's own attention, the standard library's flashAttention or, for one query a head, its flashDecoding, each timed as a small program at the plan's sizes on the device; the fastest by more than a twentieth runs. With the measurement's answer given (SKEIN_TEST_ATTENTION_COST) each of the three is chosen in turn and gives the attention's values; an attention with a mask stays the backend's; measured for real the values are the attention's whichever is chosen
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda'); ?>
--ENV--
SKEIN_PROFILE=none
SKEIN_KERNEL_NOCACHE=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Attention};
$cuda = ''; foreach (Skein\backends()['ggml'] as $d) if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = $d;
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$rnd = function (int $c, float $z) { $v = []; for ($i = 0; $i < $c; $i++) $v[] = sin($i * 0.731 + $z) * cos($i * 0.013 * $z); return $v; };
$host = fn($x) => array_values(unpack('g*', $x->to(CpuDevice::get())->buffer->toString()));
$run = function (int $hq, int $hk, int $t, int $s, int $d, bool $causal, bool $mask) use ($cuda, $T32, $rnd, $host) {
    $mk = function () use ($hq, $hk, $t, $s, $d, $causal, $mask) {
        $q = new Input('q', DType::Float32, [1, $hq, $t, $d]); $k = new Input('k', DType::Float32, [1, $hk, $s, $d]); $v = new Input('v', DType::Float32, [1, $hk, $s, $d]);
        $m = $mask ? new Input('m', DType::Bool, [$t, $s]) : null;
        return new Graph(['o' => $m ? new Attention($q, $k, $v, $m, causal: $causal) : new Attention($q, $k, $v, causal: $causal)]);
    };
    $in = ['q' => $T32($rnd($hq * $t * $d, 1.0), [1, $hq, $t, $d]), 'k' => $T32($rnd($hk * $s * $d, 2.0), [1, $hk, $s, $d]), 'v' => $T32($rnd($hk * $s * $d, 3.0), [1, $hk, $s, $d])];
    if ($mask) $in['m'] = Buffer::fromString(implode('', array_map(fn($i) => $i % 5 === 0 ? "\1" : "\0", range(1, $t * $s))))->view(DType::Bool, [$t, $s]);
    $g = $mk();
    $p = new Project(backend: 'ggml', options: ['device' => $cuda]);
    $got = $host($p->compute($g, $in)[0]);
    $n = 0; $as = "the backend's attention";
    foreach ($p->stats($g)['plans'] as $pl) { $n = max($n, $pl['backend_info']['gen_kernels'] ?? 0); foreach ($pl['attention_choices'] ?? [] as [$text]) if (preg_match("/the standard library's (\\w+) measured faster/", $text, $mm)) $as = $mm[1]; }
    $ref = $host((new Project(backend: 'reference'))->compute($mk(), $in)[0]);
    $m = 0.0; foreach ($got as $i => $x) $m = max($m, abs($x - $ref[$i]));
    return [$n, $as, $m <= 1e-3 ? "the attention's values" : "$m from the attention"];
};
foreach ([
    'the backend\'s measured fastest' => '10 100 100',
    'flashAttention measured fastest' => '100 10 50',
    'flashDecoding measured fastest' => '100 50 10',
] as $what => $cost) {
    putenv("SKEIN_TEST_ATTENTION_COST=$cost");
    echo "$what:\n";
    foreach ([
        '32 queries over 48 keys' => [6, 3, 32, 48, 64, false, false],
        'causal' => [6, 3, 32, 48, 64, true, false],
        'one query over 96 keys' => [6, 2, 1, 96, 64, false, false],
        'a head dimension ggml-cuda has no attention for (16)' => [6, 3, 32, 48, 16, true, false],
        'with a mask' => [6, 3, 32, 48, 64, false, true],
    ] as $case => $a) {
        [$n, $as, $vals] = $run(...$a);
        echo "  $case: $as", $as !== "the backend's attention" && !$n ? ' (but no generated kernel ran)' : '', ", $vals\n";
    }
}
putenv('SKEIN_TEST_ATTENTION_COST');
[$n, $as, $vals] = $run(6, 3, 32, 48, 64, true, false);
echo "measured here: $vals\n";
[$n, $as, $vals] = $run(6, 3, 32, 48, 16, true, false);
echo "measured here, a head dimension of 16: $vals\n";
?>
--EXPECT--
the backend's measured fastest:
  32 queries over 48 keys: the backend's attention, the attention's values
  causal: the backend's attention, the attention's values
  one query over 96 keys: the backend's attention, the attention's values
  a head dimension ggml-cuda has no attention for (16): the backend's attention, the attention's values
  with a mask: the backend's attention, the attention's values
flashAttention measured fastest:
  32 queries over 48 keys: flashAttention, the attention's values
  causal: flashAttention, the attention's values
  one query over 96 keys: flashAttention, the attention's values
  a head dimension ggml-cuda has no attention for (16): flashAttention, the attention's values
  with a mask: the backend's attention, the attention's values
flashDecoding measured fastest:
  32 queries over 48 keys: flashAttention, the attention's values
  causal: flashAttention, the attention's values
  one query over 96 keys: flashDecoding, the attention's values
  a head dimension ggml-cuda has no attention for (16): flashAttention, the attention's values
  with a mask: the backend's attention, the attention's values
measured here: the attention's values
measured here, a head dimension of 16: the attention's values
