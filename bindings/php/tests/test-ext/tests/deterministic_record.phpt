--TEST--
Round 99: a deterministic recipe's recorded plan (Project::plan()) names its device; replay() in a process where that device is missing (the test backend without its GPUs) is an error, and with replan: true a warning and a new plan; where it is there, the same fingerprint
--SKIPIF--
<?php if (!extension_loaded('skein_test') || !isset(Skein\backends()['test'])) die('skip needs the skein_test backend'); ?>
--INI--
skein_test.gpus=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../../helpers.inc';
use Buffers\DType;
$g = new Skein\Graph(['y' => new Skein\Add(new Skein\Input('x', DType::Float64, [3]), 1)]);
$in = ['x' => T(DType::Float64, [3], [1, 2, 3])];
if (($argv[1] ?? '') === 'replay') {
    $p = new Skein\Project(backend: 'test');
    $p->replay($g, $argv[2], replan: ($argv[3] ?? '') === 'replan');
    try { $r = $p->compute($g, $in); echo 'ran on ', $p->plan($g)['plans'][0]['device']['target'], ', fingerprint ', $p->plan($g)['fingerprint'] === $argv[4] ? 'the same' : 'another'; }
    catch (Throwable $e) { echo preg_replace('/plan [0-9a-f]{16}/', 'plan F', $e->getMessage()); }
    exit;
}
$p = new Skein\Project('test:test-gpu:1', deterministic: true);
$p->compute($g, $in);
$rec = $p->plan($g);
echo 'recorded on ', $rec['plans'][0]['device']['target'], ' (', $rec['plans'][0]['device']['physical'], ')', "\n";
$file = sys_get_temp_dir() . '/skein-rec-' . getmypid() . '.json';
file_put_contents($file, json_encode($rec));
$args = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
    : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) {
    if ($args[$i] === '-d' && str_starts_with($args[$i + 1] ?? '', 'skein_test.gpus')) { $i++; continue; }   // (the child says its own)
    if ($args[$i] !== '-f' && !str_contains($args[$i], 'skein_test.gpus')) $php[] = escapeshellarg($args[$i]);
}
$child = fn(int $gpus, string ...$a) => trim((string)shell_exec(escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . " -d skein_test.gpus=$gpus " . escapeshellarg(__FILE__) . ' ' . implode(' ', array_map('escapeshellarg', $a)) . ' 2>&1'));
echo 'with the GPUs: ', $child(1, 'replay', $file, '', $rec['fingerprint']), "\n";
echo 'without: ', $child(0, 'replay', $file, '', $rec['fingerprint']), "\n";
$r = $child(0, 'replay', $file, 'replan', $rec['fingerprint']);
echo 'without, replan: ', str_contains($r, 'planned anew (replan: true)') ? 'a warning; ' : '', substr($r, strrpos($r, 'ran on')), "\n";
unlink($file);
?>
--EXPECT--
recorded on test:test-gpu:1 (card-b)
with the GPUs: ran on test:test-gpu:1, fingerprint the same
without: deterministic: the recorded plan F cannot be replayed: it runs on test:test-gpu:1 (card-b), which is not here. Record it again (Project::plan()), or allow a new plan with a warning (replan: true)
without, replan: a warning; ran on test:cpu, fingerprint another
