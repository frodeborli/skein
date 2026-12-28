<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* (round 104) the skein-node tests: a skein-node on 127.0.0.1 (a free port) with the ggml plugin, and this process its client (the node
 * plugin loads with SKEIN_NODE set, before the first use of Skein). The node and its log go when the test ends. */

/* the skein-node binary and the node plugin next to the ggml plugin of SKEIN_PLUGIN_PATH (a build's cmake/plugins), or null */
function node_bins(): ?array
{
    foreach (explode(':', (string)getenv('SKEIN_PLUGIN_PATH')) as $p) {
        if (!str_contains($p, 'libskein-backend-ggml')) continue;
        $dir = dirname($p, 2) . '/node';
        foreach (['/skein-node', '/libskein-backend-node.so', '/libskein-backend-node.dylib'] as $f) $have[$f] = is_file($dir . $f);
        if ($have['/skein-node'] && ($have['/libskein-backend-node.so'] || $have['/libskein-backend-node.dylib']))
            return ['node' => "$dir/skein-node", 'plugin' => $dir . ($have['/libskein-backend-node.so'] ? '/libskein-backend-node.so' : '/libskein-backend-node.dylib'), 'ggml' => $p];
    }
    return null;
}

/* the skein-std autoload of the tests that run its models: SKEIN_STD's, else the tree's own */
function node_std_autoload(): string
{
    return (getenv('SKEIN_STD') ?: __DIR__ . '/../../skein-std') . '/vendor/autoload.php';
}

/* $std: the test runs a skein-std model, so it needs skein-std's vendor directory (composer install there): a tree without it skips, it does not fail */
function node_skipif(bool $std = false): void
{
    if (!extension_loaded('skein')) die('skip needs php-skein');
    if (!node_bins()) die('skip needs the ggml plugin and the node plugin and skein-node of the same build');
    if ($std && !is_file(node_std_autoload())) die('skip needs skein-std with its vendor directory (set SKEIN_STD, or composer install in bindings/php/skein-std)');
}

function node_secret(): string
{
    $f = tempnam(sys_get_temp_dir(), 'skein-node-secret-');
    file_put_contents($f, bin2hex(random_bytes(24)) . "\n");
    register_shutdown_function(fn() => @unlink($f));
    return $f;
}

/* a skein-node with these flags (--name n1 unless named), its secret given; returns [process, "127.0.0.1:port", log file] once it listens */
function node_start(string $secret, array $flags = []): array
{
    $b = node_bins();
    $s = stream_socket_server('tcp://127.0.0.1:0');
    $addr = stream_socket_get_name($s, false);
    fclose($s);
    $log = tempnam(sys_get_temp_dir(), 'skein-node-log-');
    if (!in_array('--name', $flags, true)) array_push($flags, '--name', 'n1');
    if (!in_array('--models', $flags, true)) array_push($flags, '--models', __DIR__);   /* (the node serves weight files from its model directories only) */
    $cmd = array_merge([$b['node'], '--secret', $secret, '--listen', $addr], $flags);
    $env = getenv();
    $env['SKEIN_PLUGIN_PATH'] = $b['ggml'];
    $env['SKEIN_PROFILE'] = 'none';
    $p = proc_open($cmd, [0 => ['file', '/dev/null', 'r'], 1 => ['file', $log, 'w'], 2 => ['file', $log, 'w']], $pipes, null, $env);
    register_shutdown_function(function () use ($p, $log) { $st = proc_get_status($p); if ($st['running']) { exec('kill -CONT ' . (int)$st['pid'] . ' 2>/dev/null'); proc_terminate($p, 9); } proc_close($p); @unlink($log); });
    for ($t = 0; $t < 200 && !str_contains((string)@file_get_contents($log), 'listening'); $t++) usleep(50000);
    if (!str_contains((string)file_get_contents($log), 'listening')) { echo "the node did not start:\n", file_get_contents($log); exit(1); }
    return [$p, $addr, $log];
}

/* this process as the node's client (before Skein is first used) */
function node_client(string $addr, string $secret, array $env = []): void
{
    $b = node_bins();
    putenv('SKEIN_PLUGIN_PATH=' . $b['ggml'] . ':' . $b['plugin']);
    putenv("SKEIN_NODE=$addr");
    putenv("SKEIN_NODE_SECRET=$secret");
    foreach ($env as $k => $v) putenv("$k=$v");
}

/* the node's first device of this kind ("gpu": not ggml-cpu; "cpu"), or null */
function node_device(string $kind): ?string
{
    foreach (Skein\backends()['node'] ?? [] as $d) {
        $cpu = str_contains($d, '/ggml-cpu');
        if (str_contains($d, '/ggml-rpc')) continue;
        if (($kind === 'cpu') === $cpu) return $d;
    }
    return null;
}

/* signals to the node (exec: the posix extension may not be loaded) */
function node_signal($p, string $sig): void
{
    $st = proc_get_status($p);
    exec("kill -$sig " . (int)$st['pid'] . ' 2>/dev/null');
}
