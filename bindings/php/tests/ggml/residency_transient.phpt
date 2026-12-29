--TEST--
ggml: (residency) what making a weight resident costs is once: the plan that updates it in place is compiled once and its graphs captured once (at most two: the buffers the step rotates), and every step after replays them
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'], true)) die('skip no ggml-cuda:0'); ?>
--ENV--
SKEIN_PROFILE=none
SKEIN_GGML_RUN_GRAPHS=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Tanh, Project};

if (getenv('SKEIN_TEST_HINT_CHILD')) {   // a process of its own: its stderr is a terminal, the hints (one "compile:" line a compile) come with its output
    $n = 64;
    $w = Buffer::fromString(pack('f*', ...array_map(fn($i) => sin($i * 0.37) / 8, range(0, $n * $n - 1))))->view(DType::Float32, [$n, $n]);
    $x = Buffer::fromString(pack('f*', ...array_map(fn($i) => cos($i * 0.11) / 4, range(0, $n * $n - 1))))->view(DType::Float32, [$n, $n]);
    $wi = new Input('w', DType::Float32, [$n, $n]);
    $xi = new Input('x', DType::Float32, [$n, $n]);
    $g = new Graph(['w' => new Tanh(new MatMul($xi, $wi)) * 0.5 + $wi * 0.5, 'loss' => new Skein\Sum(new MatMul($xi, $wi))]);   // (the weight updated in place)
    $p = new Project(backend: 'ggml', options: ['devices' => ['ggml:ggml-cuda:0']]);
    for ($step = 0; $step < 24; $step++) {
        $p->computeInto($g, ['w' => $w], ['w' => $w, 'x' => $x]);
        echo "@@STEP $step\n";
    }
    echo "the weight is resident: ", Skein\resident($w) ? 'yes' : 'no', "\n";
    exit;
}
$args = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
    : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$cmd = 'env SKEIN_PROFILE=none SKEIN_GGML_RUN_GRAPHS=1 SKEIN_TEST_HINT_CHILD=1 ' . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__);
$out = str_replace("\r", '', (string)shell_exec('script -qec ' . escapeshellarg($cmd) . ' /dev/null'));
$step = -1; $compiles = [];
foreach (explode("\n", $out) as $l) {   // (a pty: the hints and the output in the order they were written)
    if (preg_match('/^@@STEP (\d+)/', $l, $m)) { $step = (int)$m[1]; continue; }
    if (str_contains($l, 'compile:')) $compiles[$step] = ($compiles[$step] ?? 0) + 1;
}
echo preg_replace('/^@@STEP.*\n/m', '', implode("\n", array_filter(explode("\n", $out), fn($l) => !str_contains($l, 'compile:') && $l !== '')) ) . "\n";
echo "compiles up to step 5 (the first, and the one of the weight made resident): ", array_sum(array_filter($compiles, fn($s) => $s <= 5, ARRAY_FILTER_USE_KEY)), "\n";
echo "compiles after the weight is resident, steps 6 to 23: ", array_sum(array_filter($compiles, fn($s) => $s > 5, ARRAY_FILTER_USE_KEY)), "\n";
?>
--EXPECT--
the weight is resident: yes
compiles up to step 5 (the first, and the one of the weight made resident): 2
compiles after the weight is resident, steps 6 to 23: 0
