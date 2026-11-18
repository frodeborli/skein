--TEST--
pjrt: a CUDA device's physical id is the card's UUID (32 hex digits, through the CUDA driver: the PJRT C API has none; it was "cuda:0") and its memory is known, so the planner sees one card under pjrt and ggml (with the ggml plugin loaded too: the same id as its CUDA device's)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['pjrt']) || !array_filter(Skein\backends()['pjrt'], fn($d) => str_contains($d, 'cuda'))) die('skip no pjrt CUDA device'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
$ids = [];
foreach (Skein\devices() as $d) $ids[$d['backend']][$d['name']] = $d;
foreach ($ids['pjrt'] as $name => $d) {
    if (!str_contains($name, 'cuda')) continue;
    echo $name, ': ', preg_match('/^[0-9a-f]{32}$/', $d['physical_id']) ? 'a UUID' : 'not a UUID: ' . $d['physical_id'], ', ', $d['memory_bytes'] > 0 ? 'memory known' : 'memory unknown';
    $ggml = array_filter($ids['ggml'] ?? [], fn($g) => str_contains($g['name'], 'cuda'));
    if ($ggml && !array_filter($ggml, fn($g) => $g['physical_id'] === $d['physical_id'])) echo ', but no ggml-cuda device has that id';
    echo "\n";
}
?>
--EXPECT--
pjrt-cuda:0: a UUID, memory known
