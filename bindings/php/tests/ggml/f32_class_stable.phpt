--TEST--
ggml: a GPU's Float32 product class (precision, chunk_rows: product_class()) is a function of the device, never of the moment. Two processes that each measure it (empty caches) find the same class; a third reads it from the cache of the first (ggml-f32-products.tsv) and finds it again; a process whose first three probes cannot run (SKEIN_GGML_PROBE_FAIL=3: no memory at that moment, the GPU shared with other processes) tries them again and finds the same class; one whose probes never run is refused a plan, naming why, and is not given a lower class. Before, a probe that could not allocate counted as an inexact product, and the device's class (and the products of its plans) dropped for that process. The class is in plan()'s info (kernels.f32_products), where it came from and the retries in stats()' backend_info, the retries also in a notice
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu'))) die('skip no ggml GPU'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Project};

if (($argv[1] ?? '') === 'child') {   // one process: a Float32 product planned on the device; its class as the plan records it
    $notices = [];
    set_error_handler(function ($no, $msg) use (&$notices) { $notices[] = $msg; return true; });
    $g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [4, 32]), Buffer::fromString(pack('f*', ...array_fill(0, 32 * 8, 0.5)))->view(DType::Float32, [32, 8]))]);
    $p = new Project(backend: 'ggml', options: ['device' => $argv[2]]);
    try {
        $p->compute($g, ['x' => Buffer::fromString(pack('f*', ...array_fill(0, 4 * 32, 1.0)))->view(DType::Float32, [4, 32])]);
    } catch (Throwable $e) { echo json_encode(['error' => $e->getMessage(), 'notices' => $notices]); exit; }
    $info = $p->stats($g)['plans'][0]['backend_info'] ?? [];
    echo json_encode(['class' => $info['kernels']['f32_products'] ?? null, 'from' => $info['run_f32_class_from'] ?? null, 'retries' => $info['run_f32_probe_retries'] ?? null,
        'recorded' => $p->plan($g)['plans'][0]['info']['kernels']['f32_products'] ?? null,
        'notice' => (bool)preg_grep('/' . preg_quote($argv[2], '/') . ': the probe of its Float32 products could not run 3 time/', $notices)]);
    exit;
}
$args = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
    : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));   // (macOS: no /proc; as deterministic_plan.phpt)
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$tmp = sys_get_temp_dir() . '/skein-f32class-' . getmypid();
$child = function (string $dev, string $cache, string $env = '') use ($php, $tmp) {
    @mkdir("$tmp/$cache", 0777, true);
    $out = shell_exec('env SKEIN_CACHE_DIR=' . escapeshellarg("$tmp/$cache") . " $env " . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__) . ' child ' . escapeshellarg($dev) . ' 2>/dev/null');
    return json_decode((string)$out, true) ?? ['error' => 'no answer: ' . $out];
};
$fails = [];
foreach (Skein\backends()['ggml'] as $dev) {
    if (str_starts_with($dev, 'ggml-cpu')) continue;
    $a = $child($dev, "$dev-a");   // (a cache of its own per device: a plan on one device may class the others too)
    $b = $child($dev, "$dev-b");
    $c = $child($dev, "$dev-a");
    $d = $child($dev, "$dev-c", 'SKEIN_GGML_PROBE_FAIL=3');
    $e = $child($dev, "$dev-d", 'SKEIN_GGML_PROBE_FAIL=1000');
    $bad = [];
    if (!isset($a['class'])) $bad[] = 'the first process: ' . json_encode($a);
    if ($a['class'] !== ($a['recorded'] ?? null)) $bad[] = 'plan() records another class than stats(): ' . json_encode($a);
    if (($a['from'] ?? '') !== 'measured' || ($b['from'] ?? '') !== 'measured') $bad[] = 'the processes with empty caches did not measure: ' . json_encode([$a, $b]);
    if (($b['class'] ?? null) !== $a['class']) $bad[] = 'a second measuring process found ' . json_encode($b) . ' against ' . json_encode($a['class']);
    if (($c['from'] ?? '') !== 'cache' || ($c['class'] ?? null) !== $a['class']) $bad[] = 'the cached class: ' . json_encode($c);
    if (($d['class'] ?? null) !== $a['class'] || ($d['retries'] ?? 0) !== 3 || !($d['notice'] ?? false)) $bad[] = 'with three probes failing: ' . json_encode($d) . ' against ' . json_encode($a['class']);
    if (isset($e['class']) || !str_contains($e['error'] ?? '', 'could not be measured')) $bad[] = 'with every probe failing: ' . json_encode($e);
    if ($bad) $fails[] = "$dev: " . implode('; ', $bad);
}
echo $fails ? implode("\n", $fails) : 'every GPU: the same class in every process, retried probes included; never-running probes refuse the plan', "\n";
exec('rm -rf ' . escapeshellarg($tmp));
?>
--EXPECT--
every GPU: the same class in every process, retried probes included; never-running probes refuse the plan
