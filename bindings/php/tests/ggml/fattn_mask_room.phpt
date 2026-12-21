--TEST--
ggml-cuda, issue #21: flash attention's masks have room for the rows its scan reads (flash_attn_mask_to_KV_max reads a query tile's rows, up to 64, of every sequence: past the end of a mask of fewer, the plan's input memory, it faulted with "an illegal memory access" in SkeinApp's soak). Decode steps of 2 and 3 rows over slot pools (the batched flash attention, keys of a multiple of 256: the mask is scanned), and attention() of 2 sequences, run under compute-sanitizer's memcheck: no access outside the device's memory. Needs a compute-sanitizer that runs (SKEIN_COMPUTE_SANITIZER, else the one on PATH)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'], true)) die('skip no ggml-cuda:0');
if (!is_readable('/proc/self/cmdline')) die('skip needs /proc/self/cmdline (the PHP command for the child)');
$san = getenv('SKEIN_COMPUTE_SANITIZER') ?: trim((string) shell_exec('command -v compute-sanitizer 2>/dev/null'));
if ($san === '') die('skip no compute-sanitizer (SKEIN_COMPUTE_SANITIZER)');
$v = (string) shell_exec(escapeshellarg($san) . ' --tool memcheck ' . escapeshellarg(PHP_BINARY) . ' -n -r "echo 1;" 2>&1');
// (a program without CUDA ends "before the first instrumented API call": the sanitizer runs; without its injection library it does not)
if (!str_contains($v, 'COMPUTE-SANITIZER') || str_contains($v, 'Unable to find')) die('skip compute-sanitizer does not run here (' . trim(implode(' ', array_slice(explode("\n", $v), 0, 2))) . ')'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
if (($argv[1] ?? '') === 'child') {
    // (the child, under the sanitizer: the runs whose masks are scanned)
    $rand = function (array $s, int $seed) { mt_srand($seed); return (new Skein\Cast(Buffers\Buffer::fromString(pack('g*', ...array_map(fn() => mt_rand(-1000, 1000) / 1000, range(1, array_product($s)))))->view(Buffers\DType::Float32, $s), Buffers\DType::Float16))->compute(); };
    $ints = fn(array $v) => Buffers\Buffer::fromString(pack('q*', ...$v))->view(Buffers\DType::Int64, [count($v)]);
    $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'attn_decode' => 'off']);
    $ref = new Skein\Project(backend: 'reference');
    $in = fn($name, $t) => new Skein\Input($name, $t->dtype, $t->shape->toArray());
    $worst = 0.0;
    $flat = fn($t) => iterator_to_array(new RecursiveIteratorIterator(new RecursiveArrayIterator((new Skein\Cast($t->to(Buffers\CpuDevice::get()), Buffers\DType::Float32))->compute()->jsonSerialize())), false);
    foreach ([[2, 4096], [3, 1024]] as $n => [$B, $MAX]) {   // [rows, cache positions]
        [$H, $Hk, $D, $S] = [4, 2, 64, 4];
        $x = ['q' => $rand([$B, 1, $H * $D], 1 + $n), 'k' => $rand([$B, 1, $Hk * $D], 2), 'v' => $rand([$B, 1, $Hk * $D], 3), 'kp' => $rand([$S, $Hk, $MAX, $D], 4), 'vp' => $rand([$S, $Hk, $MAX, $D], 5)];
        [$o] = array_values((new Skein\AttentionKv($in('q', $x['q']), $in('k', $x['k']), $in('v', $x['v']), $in('kp', $x['kp']), $in('vp', $x['vp']), new Skein\Input('pos', Buffers\DType::Int64, ['batch']), $H, $Hk, null, 0, 'heads', new Skein\Input('sl', Buffers\DType::Int64, ['batch'])))->results);
        $g = new Skein\Graph(['o' => $o]);
        $args = $x + ['pos' => $ints(array_slice([$MAX - 1, 5, 300], 0, $B)), 'sl' => $ints(array_slice([3, 0, 1], 0, $B))];
        $A = $flat($p->compute($g, $args)[0]);
        $O = $flat($ref->compute($g, $args)[0]);
        foreach ($O as $i => $w) $worst = max($worst, abs($A[$i] - $w) / (1 + abs($w)));
    }
    // attention() of 2 sequences, causal, a Bool mask: the mask made in the graph
    [$T, $S] = [3, 256];
    $q = $rand([2, 4, $T, 64], 7); $k = $rand([2, 2, $S, 64], 8); $v = $rand([2, 2, $S, 64], 9);
    $m = Buffers\Buffer::fromString(str_repeat("\0", 2 * $T * $S))->view(Buffers\DType::Bool, [2, 1, $T, $S]);
    $a = new Skein\Attention($in('q', $q), $in('k', $k), $in('v', $v), $in('m', $m), causal: true);
    $g = new Skein\Graph(['o' => $a]);
    $args = ['q' => $q, 'k' => $k, 'v' => $v, 'm' => $m];
    $A = $flat($p->compute($g, $args)[0]);
    $O = $flat($ref->compute($g, $args)[0]);
    foreach ($O as $i => $w) if (!is_nan($w)) $worst = max($worst, abs($A[$i] - $w) / (1 + abs($w)));
    echo $worst <= 1e-2 ? "agree\n" : "off by $worst\n";
    exit(0);
}
$san = getenv('SKEIN_COMPUTE_SANITIZER') ?: trim((string) shell_exec('command -v compute-sanitizer 2>/dev/null'));
$php = array_values(array_filter(explode("\0", file_get_contents('/proc/self/cmdline')), fn($a) => $a !== ''));
// (this process's command up to its script, the script given again as the child's)
$script = $_SERVER['SCRIPT_FILENAME'];
$at = array_search($script, $php, true);
$cmd = array_merge([$san, '--tool', 'memcheck', '--print-limit', '4'], $at === false ? [PHP_BINARY] : array_slice($php, 0, $at), [$script, 'child']);
$out = (string) shell_exec(implode(' ', array_map('escapeshellarg', $cmd)) . ' 2>&1');
echo str_contains($out, 'agree') ? "results agree with the reference\n" : "child: " . substr($out, 0, 2000) . "\n";
echo preg_match('/ERROR SUMMARY: 0 errors/', $out) ? "no access outside the device's memory\n" : "memcheck: " . implode("\n", array_slice(preg_grep('/Invalid|out of bounds|ERROR SUMMARY|at 0x| by thread/', explode("\n", $out)), 0, 8)) . "\n";
?>
--EXPECT--
results agree with the reference
no access outside the device's memory
