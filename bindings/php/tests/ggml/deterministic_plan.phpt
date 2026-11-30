--TEST--
Round 99: deterministic freezes and records the plan: a placed graph over a GPU and the CPU repeats bit for bit; Project::plan() records it, its fingerprint is the same in another process, replay() there gives the same plan and bits; a recorded device that is not here, another plugin build or another graph is an error, replan: true a warning and a new plan
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml']) || !in_array('ggml-cpu:0', Skein\backends()['ggml'], true)) die('skip needs the ggml plugin with ggml-cpu'); ?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Add, Tanh, Project};

$F = fn(array $v, array $shape) => Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, $shape);
$n = 256;
$x = new Input('x', DType::Float32, [4, $n]);
$y = $x;
for ($i = 0; $i < 6; $i++) $y = new Tanh(new Add(new MatMul($y, $F(array_map(fn($k) => sin($k * 0.37 + $i) / 16, range(0, $n * $n - 1)), [$n, $n])), 0.01));
$g = new Graph(['y' => $y]);
$in = ['x' => $F(array_map(fn($k) => cos($k * 0.1), range(0, 4 * $n - 1)), [4, $n])];
$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu')))[0] ?? null;
$devs = ($gpu ? "ggml:$gpu, " : '') . 'ggml:ggml-cpu:0';
$bits = fn(Project $p) => md5(pack('f*', ...array_merge(...$p->compute($g, $in)[0]->to(\Buffers\CpuDevice::get())->jsonSerialize())));

$mode = $argv[1] ?? '';
if ($mode === 'fresh') { $p = new Project($devs, deterministic: true); $b = $bits($p); echo $p->plan($g)['fingerprint'], ' ', $b; exit; }
if ($mode === 'replay' || $mode === 'replay-options') {
    $p = $mode === 'replay' ? new Project($devs) : new Project($devs, options: ['quant_head' => 'off', 'f16_sums' => 'on']);   // (other plugin options: the record's are used)
    $p->replay($g, $argv[2], replan: ($argv[3] ?? '') === 'replan');
    try { $b = $bits($p); echo $p->plan($g)['fingerprint'], ' ', $b; } catch (Throwable $e) { echo 'error: ', $e->getMessage(); }
    exit;
}

// the same plan, the same bits, run after run
$p = new Project($devs, deterministic: true);
$runs = [$bits($p), $bits($p), $bits($p)];
echo 'three runs identical: ', count(array_unique($runs)) === 1 ? 'yes' : 'no', "\n";
$rec = $p->plan($g);
$pl = $rec['plans'][0] ?? [];
echo 'recorded: deterministic ', json_encode($rec['deterministic']), ', ', count($rec['plans']), ' plan, placed in ', count($pl['placement']['stages'] ?? []) > 0 ? 'stages' : 'none',
    ', fingerprint ', preg_match('/^[0-9a-f]{16}$/', $rec['fingerprint']) ? 'hex' : $rec['fingerprint'], "\n";

// another process: the same fingerprint and bits; replaying the record there too
$args = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
    : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$child = fn(string ...$a) => trim((string)shell_exec(escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__) . ' ' . implode(' ', array_map('escapeshellarg', $a)) . ' 2>&1'));
$want = $rec['fingerprint'] . ' ' . $runs[0];
echo 'another process: ', $child('fresh') === $want ? 'the same' : 'other: ' . $child('fresh'), "\n";
$file = sys_get_temp_dir() . '/skein-plan-' . getmypid() . '.json';
file_put_contents($file, json_encode($rec));
echo 'replayed in another process: ', ($r = $child('replay', $file)) === $want ? 'the same' : "other: $r", "\n";
echo 'replayed with other plugin options given: ', ($r = $child('replay-options', $file)) === $want ? 'the same (the recorded options are used)' : "other: $r", "\n";
echo 'the kernels in effect recorded per stage: ', isset($pl['info'][0]['kernels']['quant_head']) ? 'yes' : json_encode($pl['info'] ?? null), "\n";

// what cannot be replayed: a device that is not here (an error; replan: a warning and a new plan), another plugin build, another graph
$gone = $rec;
$gone['plans'][0]['placement']['devices'][0]['target'] = 'ggml:ggml-nosuch:9';
$gone['plans'][0]['placement']['devices'][0]['physical'] = 'nosuch';
file_put_contents($file, json_encode($gone));
echo preg_replace('/plan [0-9a-f]{16}/', 'plan F', $child('replay', $file)), "\n";
$r = $child('replay', $file, 'replan');
echo str_contains($r, 'planned anew (replan: true)') && preg_match('/[0-9a-f]{16} [0-9a-f]{32}$/', $r) ? 'replan: a warning, and it ran' : "replan: $r", "\n";
$other = $rec;
$other['plugins']['ggml'] = '0000000000000000';
file_put_contents($file, json_encode($other));
echo preg_replace('/plan [0-9a-f]{16}|\(0+; this is [0-9a-f]+\)/', 'plan F', $child('replay', $file)), "\n";
$other = $rec;
$other['plans'][0]['key'] = 'ffffffffffffffff';
file_put_contents($file, json_encode($other));
echo preg_replace('/plan [0-9a-f]{16}|\([0-9a-f]{16}\)/', 'plan F', $child('replay', $file)), "\n";
unlink($file);
?>
--EXPECT--
three runs identical: yes
recorded: deterministic true, 1 plan, placed in stages, fingerprint hex
another process: the same
replayed in another process: the same
replayed with other plugin options given: the same (the recorded options are used)
the kernels in effect recorded per stage: yes
error: deterministic: the recorded plan F cannot be replayed: it runs on ggml:ggml-nosuch:9 (nosuch), which is not here. Record it again (Project::plan()), or allow a new plan with a warning (replan: true)
replan: a warning, and it ran
error: deterministic: the recorded plan F cannot be replayed: it was recorded with another build of the backend ggml plan F. Record it again (Project::plan()), or allow a new plan with a warning (replan: true)
error: deterministic: the recorded plan F cannot be replayed: it has no plan for this program plan F: it was recorded for another graph, other input shapes or other settings. Record it again (Project::plan()), or allow a new plan with a warning (replan: true)
