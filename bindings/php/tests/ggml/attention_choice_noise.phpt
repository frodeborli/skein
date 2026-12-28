--TEST--
ggml-cuda (compiler 4): a measured choice leaves the default only where the gap is clearly above the measurement's noise: the library's flashAttention against the backend's attention, the backend's timed twice in the same measurement (r, how far apart its two times are). It takes the library only where it is faster by more than a twentieth of its time and by more than twice r. Before, a gap of 5 % decided whatever the noise: on a loaded card one sample, 29.6 against 32.1 us, put attention_many's D 48 on the library, and every later process kept that
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda'); ?>
--ENV--
SKEIN_PROFILE=none
SKEIN_KERNEL_NOCACHE=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Graph, Input, Project, Attention};
$cuda = ''; foreach (Skein\backends()['ggml'] as $d) if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = $d;
$choice = function () use ($cuda) {
    /* (attention_choice.phpt's first case: 32 queries over 48 keys, heads of 64) */
    $q = new Input('q', DType::Float32, [1, 6, 32, 64]); $k = new Input('k', DType::Float32, [1, 3, 48, 64]); $v = new Input('v', DType::Float32, [1, 3, 48, 64]);
    $g = new Graph(['o' => new Attention($q, $k, $v)]);
    $p = new Project(backend: 'ggml', options: ['device' => $cuda]);
    $one = fn(array $s) => Buffers\Buffer::fromString(pack('g*', ...array_fill(0, array_product($s), 0.5)))->view(DType::Float32, $s);
    $p->compute($g, ['q' => $one([1, 6, 32, 64]), 'k' => $one([1, 3, 48, 64]), 'v' => $one([1, 3, 48, 64])]);
    $as = "the backend's attention";
    foreach ($p->stats($g)['plans'] as $pl) foreach ($pl['attention_choices'] ?? [] as [$text]) if (preg_match("/the standard library's (\\w+) measured faster/", $text, $mm)) $as = $mm[1];
    return $as;
};
// [the backend's time, the library's, r] in us
foreach ([
    '8 % faster, the backend\'s two times 1.5 us apart (noise)' => [32.1, 29.6, 1.5],
    '8 % faster, 0.2 us apart' => [32.1, 29.6, 0.2],
    '4 % faster, nothing apart' => [32.1, 30.8, 0.0],
    '30 % faster, 1.5 us apart' => [42.0, 29.6, 1.5],
] as $what => [$t0, $t1, $r]) {
    putenv("SKEIN_TEST_ATTENTION_COST=$t0 $t1 0 0 0 $r");
    echo "$what: ", $choice(), "\n";
}
putenv('SKEIN_TEST_ATTENTION_COST');
?>
--EXPECT--
8 % faster, the backend's two times 1.5 us apart (noise): the backend's attention
8 % faster, 0.2 us apart: flashAttention
4 % faster, nothing apart: the backend's attention
30 % faster, 1.5 us apart: flashAttention
