--TEST--
ggml-cuda: reading or waiting for the result of a deferred run (->value, Skein\ready()) outside a fiber waits on the thread that made it, on its core (it does not sleep on the waiter's pipe: the host code after a sleep ran 2.6x slower)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0');
if (!is_readable('/proc/thread-self/stat')) die('skip needs /proc/thread-self/stat'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Sum};

$ticks = function (): int { $f = explode(' ', substr(file_get_contents('/proc/thread-self/stat'), strrpos(file_get_contents('/proc/thread-self/stat'), ')') + 2)); return (int)$f[11] + (int)$f[12]; };   // (this thread's user and system ticks)
$dev = new Skein\ggml\Device('ggml-cuda:0');
$n = 4096;
$mk = fn() => Buffer::fromString(pack('g*', ...array_fill(0, $n * $n, 0.001)))->view(DType::Float32, [$n, $n])->to($dev);
[$a, $b, $c] = [$mk(), $mk(), $mk()];
$x = new Input('a', DType::Float32, [$n, $n]); $w = [new Input('b', DType::Float32, [$n, $n]), new Input('c', DType::Float32, [$n, $n])];
for ($i = 0; $i < 40; $i++) $x = new MatMul($x, $w[$i % 2]);   // (a chain: about a tenth of a second on a fast card)
$g = new Graph(['loss' => new Sum($x)]);
$p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$out = Buffer::fromString("\0\0\0\0")->view(DType::Float32, [])->to($dev);
for ($i = 0; $i < 3; $i++) $p->computeInto($g, ['loss' => $out], ['a' => $a, 'b' => $b, 'c' => $c]);
$out->value;
foreach (['->value' => fn() => $out->value, 'Skein\ready()' => fn() => Skein\ready($out)] as $label => $wait) {
    $best = 0.0; $seen = 0; $walls = [];
    for ($rep = 0; $rep < 5; $rep++) {
        $was = Skein\defer_runs(true);
        $p->computeInto($g, ['loss' => $out], ['a' => $a, 'b' => $b, 'c' => $c]);
        Skein\defer_runs($was);
        $t0 = $ticks(); $w0 = hrtime(true);
        $wait();
        $wall = (hrtime(true) - $w0) / 1e9; $cpu = ($ticks() - $t0) / (int)shell_exec('getconf CLK_TCK');
        $walls[] = round($wall, 3);
        if ($wall >= 0.05) { $seen++; $best = max($best, $cpu / $wall); }
        $out->value;
    }
    echo "$label: waits of 50 ms or more measured: ", $seen >= 2 ? 'yes' : "NO (" . implode(' ', $walls) . ")", "\n";
    echo "$label: the waiting thread kept its core (cpu time at least half of the wait): ", $best >= 0.5 ? 'yes' : sprintf('NO (%.2f)', $best), "\n";
}
?>
--EXPECT--
->value: waits of 50 ms or more measured: yes
->value: the waiting thread kept its core (cpu time at least half of the wait): yes
Skein\ready(): waits of 50 ms or more measured: yes
Skein\ready(): the waiting thread kept its core (cpu time at least half of the wait): yes
