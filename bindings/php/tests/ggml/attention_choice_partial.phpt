--TEST--
ggml-cuda: attention's measured choice at lengths that are no multiples of the standard library's tiles (decision 42: flashAttention and flashDecoding take any length, the last tile shorter): the choice is made and the chosen implementation gives the attention's values; primes on both sides, n % 32 of 1 and of 31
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
$T32 = fn(array $v, array $sh) => (new Skein\Cast(Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh), DType::Float16))->compute();   /* (compiler 4: Float16 values, the Float16 kernels this test was written for; Float32 at 'medium' is attention_bf16.phpt's) */
$rnd = function (int $c, float $z) { $v = []; for ($i = 0; $i < $c; $i++) $v[] = sin($i * 0.731 + $z) * cos($i * 0.013 * $z); return $v; };
$host = fn($x) => array_values(unpack('g*', (new Skein\Cast($x->to(CpuDevice::get()), DType::Float32))->compute()->buffer->toString()));
$run = function (int $hq, int $hk, int $t, int $s, int $d, bool $causal, bool $mask) use ($cuda, $T32, $rnd, $host) {
    $mk = function () use ($hq, $hk, $t, $s, $d, $causal, $mask) {
        $q = new Input('q', DType::Float16, [1, $hq, $t, $d]); $k = new Input('k', DType::Float16, [1, $hk, $s, $d]); $v = new Input('v', DType::Float16, [1, $hk, $s, $d]);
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
    'flashAttention measured fastest' => '100 10 50',
    'flashDecoding measured fastest' => '100 50 10',
] as $what => $cost) {
    putenv("SKEIN_TEST_ATTENTION_COST=$cost");
    echo "$what:\n";
    foreach ([
        '127 queries (32 x 3 + 31) over 97 keys (32 x 3 + 1)' => [6, 3, 127, 97, 64, false, false],
        'causal, 97 queries over 127 keys' => [6, 3, 97, 127, 64, true, false],
        'causal, 67 queries over 67 keys (two tiles and 3)' => [6, 3, 67, 67, 64, true, false],
        'one query over 383 keys (12 tiles, the last of 31: three parts of four tiles)' => [6, 2, 1, 383, 64, false, false],
        'one query over 257 keys (9 tiles, the last of one key: three parts of 86, 86 and 85)' => [6, 2, 1, 257, 64, false, false],
        'one query over 992 keys (31 tiles: parts of four tiles, the last of three)' => [6, 2, 1, 992, 64, false, false],
    ] as $case => $a) {
        [$n, $as, $vals] = $run(...$a);
        echo "  $case: $as", $as !== "the backend's attention" && !$n ? ' (but no generated kernel ran)' : '', ", $vals\n";
    }
}
putenv('SKEIN_TEST_ATTENTION_COST');
[$n, $as, $vals] = $run(6, 3, 97, 127, 64, true, false);
echo "measured here: $vals\n";
?>
--EXPECT--
flashAttention measured fastest:
  127 queries (32 x 3 + 31) over 97 keys (32 x 3 + 1): flashAttention, the attention's values
  causal, 97 queries over 127 keys: flashAttention, the attention's values
  causal, 67 queries over 67 keys (two tiles and 3): flashAttention, the attention's values
  one query over 383 keys (12 tiles, the last of 31: three parts of four tiles): flashAttention, the attention's values
  one query over 257 keys (9 tiles, the last of one key: three parts of 86, 86 and 85): flashAttention, the attention's values
  one query over 992 keys (31 tiles: parts of four tiles, the last of three): flashAttention, the attention's values
flashDecoding measured fastest:
  127 queries (32 x 3 + 31) over 97 keys (32 x 3 + 1): flashAttention, the attention's values
  causal, 97 queries over 127 keys: flashAttention, the attention's values
  causal, 67 queries over 67 keys (two tiles and 3): flashAttention, the attention's values
  one query over 383 keys (12 tiles, the last of 31: three parts of four tiles): flashDecoding, the attention's values
  one query over 257 keys (9 tiles, the last of one key: three parts of 86, 86 and 85): flashDecoding, the attention's values
  one query over 992 keys (31 tiles: parts of four tiles, the last of three): flashDecoding, the attention's values
measured here: the attention's values
