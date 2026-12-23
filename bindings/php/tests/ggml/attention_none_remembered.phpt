--TEST--
ggml: "no implementation of the standard library has a kernel here" is an answer of attention's measured choice, remembered on disk like a measured one (compiler round 14). Heads of 320: a tile held twice is more than a group's memory, no candidate has a kernel of its own, nothing is timed. That was not written, and every process formed the candidates again to learn the same (2.4 s each). The second process reads it: it measures nothing, runs the backend's attention, and its plan still names the implementation without a kernel and why
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Attention};

if (($argv[1] ?? '') === 'child') {   // one process: the attention planned and run; what it measured (SKEIN_TIMING's lines) is the parent's to read
    [$hq, $hk, $d, $t] = [4, 2, 320, 40];
    $dt = DType::Float32;
    $rnd = function (array $sh, float $z) { $v = []; for ($i = 0; $i < array_product($sh); $i++) $v[] = sin($i * 0.731 + $z) * cos($i * 0.013 * $z); return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh); };
    $g = new Graph(['o' => new Attention(new Input('q', $dt, [1, $hq, $t, $d]), new Input('k', $dt, [1, $hk, $t, $d]), new Input('v', $dt, [1, $hk, $t, $d]), causal: true)]);
    $in = ['q' => $rnd([1, $hq, $t, $d], 1.0), 'k' => $rnd([1, $hk, $t, $d], 2.0), 'v' => $rnd([1, $hk, $t, $d], 3.0)];
    $host = fn($x) => array_merge(...array_merge(...$x->to(CpuDevice::get())->jsonSerialize()[0]));
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $got = $host($p->compute($g, $in)[0]);
    $ref = $host((new Project(backend: 'reference'))->compute($g, $in)[0]);
    $m = 0.0; foreach ($got as $i => $x) $m = max($m, is_nan($x) ? INF : abs($x - $ref[$i]));
    $chosen = 0; $said = false;
    foreach ($p->stats($g)['plans'] ?? [] as $pl) {
        $chosen += count($pl['attention_choices'] ?? []);
        foreach ($pl['kernels_declined'] ?? [] as [$text]) $said = $said || preg_match("/^attention on ggml: the standard library's flashAttention had no kernel of its own when this attention's implementations were measured: .* shared memory a group/", $text);
    }
    echo "\nCHILD ", json_encode(['values' => $m <= 1e-3, 'library' => $chosen, 'said' => (bool)$said]), "\n";
    exit;
}
$args = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
    : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$tmp = sys_get_temp_dir() . '/skein-attn-none-' . getmypid();
@mkdir($tmp, 0777, true);
$child = function () use ($php, $tmp) {
    $out = (string)shell_exec('env -u SKEIN_KERNEL_NOCACHE -u SKEIN_TEST_ATTENTION_COST -u SKEIN_ATTENTION_MEASURE SKEIN_PROFILE=none SKEIN_TIMING=1 SKEIN_CACHE_DIR=' . escapeshellarg($tmp) . ' ' . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__) . ' child 2>&1');
    $r = preg_match('/^CHILD (.*)$/m', $out, $mm) ? json_decode($mm[1], true) : ['error' => substr($out, -600)];
    $r['measured'] = preg_match_all('/^attention: .* measured in [0-9.]+ ms: .*not measured, the backend\'s kept: no implementation of the standard library runs as a generated kernel here/m', $out);
    $r['any'] = preg_match_all('/^attention: .* measured in /m', $out);
    return $r;
};
$a = $child();
$files = 0;
foreach (glob("$tmp/kernels/*.cost") ?: [] as $f) if (preg_match('/^0\.000 0\.000 0\.000 0 0 none\n/', (string)file_get_contents($f))) $files++;
$b = $child();
$ok = fn($r) => ($r['values'] ?? false) && ($r['library'] ?? 1) === 0 && ($r['said'] ?? false);
echo "the first process: ", $ok($a) && $a['measured'] === 1 && $a['any'] === 1 ? "forms the candidates once, none has a kernel; the backend's attention, the plan says why" : json_encode($a), "\n";
echo "on disk: ", $files === 1 ? "the answer" : "$files files with it", "\n";
echo "the second process: ", $ok($b) && $b['any'] === 0 ? "measures nothing; the backend's attention, the plan says why" : json_encode($b), "\n";
exec('rm -rf ' . escapeshellarg($tmp));
?>
--EXPECT--
the first process: forms the candidates once, none has a kernel; the backend's attention, the plan says why
on disk: the answer
the second process: measures nothing; the backend's attention, the plan says why
