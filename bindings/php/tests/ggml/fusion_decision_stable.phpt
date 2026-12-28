--TEST--
ggml-cuda (compiler 4): fusion's measured decision is the same in two fresh processes, and a kernel that is a known win in a training step is kept: the bias add and gelu of the chess encoder's feed-forward at d = 512 (64 x 128 x 2,048, the sum kept for the gradient), kernel e620734c. Before, a kernel was formed only where it was measured faster than its operations by more than twice what the measurement tells apart: this one measures some 145 against 168 us, its two timings 24 us apart, and was declined in 4 of 5 fresh processes of the chess step (formed in the fifth); declined, the step paid 0.5 ms of GPU time more (12 kernels of 97 us against operations of 140)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Add, Gelu, Graph, Input, MatMul, Project};

if (($argv[1] ?? '') === 'child') {   // one process, its own cache: the feed-forward's first half planned, measured and run
    [$n, $d, $f] = [8192, 512, 2048];
    $rnd = fn(array $sh, float $z) => Buffer::fromString(str_repeat(pack('g*', ...array_map(fn($i) => sin($i * 0.731 + $z) * 0.5, range(0, 1023))), intdiv(array_product($sh), 1024)))->view(DType::Float32, $sh);
    $h = new Add(new MatMul(new Input('x', DType::Float32, [64, $n / 64, $d]), new Input('w', DType::Float32, [$d, $f])), new Input('b', DType::Float32, [$f]));
    $g = new Graph(['h' => $h, 'y' => new Gelu($h)]);   // (both results, as a training step keeps the sum for gelu's gradient)
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $in = ['x' => $rnd([64, $n / 64, $d], 1.0), 'w' => $rnd([$d, $f], 2.0), 'b' => $rnd([$f], 3.0)];
    for ($r = 0; $r < 3; $r++) $p->compute($g, $in);
    $k = 0; $declined = [];
    foreach ($p->stats($g)['plans'] as $pl) { $k += $pl['backend_info']['gen_kernels'] ?? 0; foreach ($pl['kernels_declined'] ?? [] as $dd) $declined[] = $dd[0]; }
    echo "\nCHILD ", json_encode(['kernels' => $k, 'declined' => $declined]), "\n";
    exit;
}
$args = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
    : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$child = function (string $tag) use ($php) {
    $tmp = sys_get_temp_dir() . "/skein-fusion-stable-$tag-" . getmypid();
    @mkdir($tmp, 0777, true);
    $out = (string)shell_exec('env -u SKEIN_KERNEL_NOCACHE -u SKEIN_TEST_KERNEL_COST -u SKEIN_FUSE_MEASURE -u SKEIN_FUSE SKEIN_PROFILE=none SKEIN_FUSE_DEBUG=1 SKEIN_CACHE_DIR=' . escapeshellarg($tmp) . ' ' . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__) . ' child 2>&1');
    exec('rm -rf ' . escapeshellarg($tmp));
    $r = preg_match('/^CHILD (.*)$/m', $out, $m) ? json_decode($m[1], true) : ['error' => substr($out, -600)];
    $r['measured'] = preg_match_all('/^fusion: kernel [0-9a-f]+ at \d+ rows on .* measured in /m', $out);
    return $r;
};
$a = $child('a');
$b = $child('b');
echo "the first process: ", ($a['kernels'] ?? 0) >= 1 && ($a['declined'] ?? [1]) === [] && $a['measured'] >= 1 ? "measures the kernel and keeps it" : json_encode($a), "\n";
echo "the second, a cache of its own: ", ($b['kernels'] ?? -1) === ($a['kernels'] ?? -2) && ($b['declined'] ?? [1]) === ($a['declined'] ?? [2]) ? "the same decisions" : json_encode($b), "\n";
?>
--EXPECT--
the first process: measures the kernel and keeps it
the second, a cache of its own: the same decisions
