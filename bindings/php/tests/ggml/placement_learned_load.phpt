--TEST--
placement (cleanup 9 fix): a target's speeds remembered from a busy machine do not stay: each process samples a run's cost again and keeps the best, and a remembered cost far above the fresh one has the target measured again, each figure the better of the two. Before, the first measure was kept for good: ggml-cpu's run cost learned under a gate's load (6.7 ms against 0.1 ms idle) made a one-token step cheaper on reference:cpu in every later process. Here the cache holds what such a load leaves: the run cost 65 times the idle one, the rates a 65th (a busy loop in the test does not move a best of 20 runs enough to stand for a loaded machine, and would load the machine's other work)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip');
if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cpu:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Graph, Input, Project};
if (getenv('SKEIN_TEST_LEARN_CHILD')) {   // a process of its own: the speeds libskein plans with for ggml-cpu
    $p = (new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]))->placement(new Graph(['y' => new Input('x', DType::Float32, [4]) + 1.0]));
    echo json_encode($p['speeds']['ggml:ggml-cpu:0'] ?? null);
    exit;
}
$args = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
    : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$dir = sys_get_temp_dir() . '/skein-learn-' . getmypid(); @mkdir($dir);
$child = fn() => json_decode((string)shell_exec('env SKEIN_PROFILE=none SKEIN_CACHE_DIR=' . escapeshellarg($dir) . ' SKEIN_TEST_LEARN_CHILD=1 ' . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__)), true);
$file = "$dir/placement-learned.json";
$idle = $child();                                        // an empty cache: measured
$doc = json_decode((string)file_get_contents($file), true);
$keys = array_filter(array_keys($doc), fn($k) => str_starts_with($k, 'speed|ggml:ggml-cpu:0|'));
foreach ($keys as $k) {                                  // as a busy machine leaves it
    if (str_ends_with($k, '|run_ns')) $doc[$k] *= 65;
    elseif (preg_match('/\|(bw|f32|f16|rowmv)$/', $k)) $doc[$k] = max(1, intdiv($doc[$k], 65));
}
file_put_contents($file, json_encode($doc));
$after = $child();                                       // a later process on the idle machine, with that cache
$doc2 = json_decode((string)file_get_contents($file), true);
$run = array_values(array_filter($keys, fn($k) => str_ends_with($k, '|run_ns')))[0] ?? '';
echo 'measured and remembered: ', $idle && $run !== '' ? 'yes' : 'NO ' . json_encode(array_keys($doc)), "\n";
echo 'the run cost planned with after the load: ', $after['run_us'] <= max(3 * $idle['run_us'], $idle['run_us'] + 50) ? 'near the idle one' : "STILL {$after['run_us']} us (idle {$idle['run_us']} us)", "\n";
echo 'the memory rate: ', $after['memory_gbps'] >= $idle['memory_gbps'] / 3 ? 'near the idle one' : "STILL {$after['memory_gbps']} GB/s (idle {$idle['memory_gbps']})", "\n";
echo 'the cache holds it: ', ($doc2[$run] ?? PHP_INT_MAX) <= 3 * ($doc[$run] / 65) + 50000 ? 'yes' : 'NO ' . ($doc2[$run] ?? 'none'), "\n";
array_map('unlink', glob("$dir/*")); @rmdir($dir);
?>
--EXPECT--
measured and remembered: yes
the run cost planned with after the load: near the idle one
the memory rate: near the idle one
the cache holds it: yes
