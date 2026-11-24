--TEST--
ggml: a decode loop whose token stays on the device (round 96): Skein\defer_runs(), each run queued while the last computes, the token written by one run and read by the next as a device tensor, the table looked up in read where it is in host memory (mapped on ggml-cuda), the state updated in place; tokens and state as the same loop run step by step through the host, on every ggml device. A device token written from the host is checked again before a run reads it (out of range: an error, nothing read out of bounds)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Take, MatMul, Transpose, Tanh, Add, Mul, Reshape};
use Skein\{Arange, Cast, Equal, Max, Neg, Where};
// skein-std's Argmax: the first largest, for a row with a NaN its first NaN
function first($x, int $n) { $idx = new Reshape(new Arange(0, $n, 1, DType::Int32), [1, $n]); return new Cast(new Neg(new Max(new Neg(new Where(new Equal($x, new Max($x, -1, true)), $idx, $n)), -1)), DType::Int64); }
function am($x, int $n) { $r = first($x, $n); return new Where(new Equal($r, $n), first(new Cast(new Equal(new Cast(new Equal($x, $x), DType::Bool), false), DType::Float32), $n), $r); }
$V = 1000; $H = 64;
$v = []; for ($i = 0; $i < $V * $H; $i++) $v[] = sin($i * 0.37 + 1.0);
$E = Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [$V, $H]);
$w = []; for ($i = 0; $i < $H * $H; $i++) $w[] = cos($i * 0.11) * 0.3;
$W = Buffer::fromString(pack('g*', ...$w))->view(DType::Float32, [$H, $H]);
$tok = new Input('tokens', DType::Int64, [1, 1]);
$acc = new Input('acc', DType::Float32, [1, $H]);
$x = new Reshape(new Take($E, $tok, 0), [1, $H]);
$h = new Tanh(new Add(new MatMul(new Add($x, new Mul($acc, 0.5)), $W), 0.1));
$g = new Graph(['next' => am(new MatMul($h, new Transpose($E, 0, 1)), $V), 'out.acc' => new Add(new Mul($acc, 0.9), $h)]);
$host = fn($t) => $t->buffer->device->hostAccessible ? $t : $t->to(CpuDevice::get());
$ok = [];
foreach (Skein\backends()['ggml'] as $d) {
    if (str_starts_with($d, 'ggml-rpc')) continue;
    $p = new Project(backend: 'ggml', options: ['device' => $d]);
    $dev = new Skein\ggml\Device($d);
    $zero = fn() => Buffer::fromString(str_repeat("\0", 4 * $H))->view(DType::Float32, [1, $H])->to($dev);
    // through the host: each token read back and given to the next run
    $a = $zero(); $t = 7; $want = [];
    $nx = Buffer::fromString(pack('q', 0))->view(DType::Int64, [1]);
    for ($s = 0; $s < 24; $s++) {
        $p->computeInto($g, ['next' => $nx, 'out.acc' => $a], ['tokens' => Buffer::fromString(pack('q', $t))->view(DType::Int64, [1, 1]), 'acc' => $a]);
        $want[] = $t = (int)$nx[0];
    }
    $wantAcc = $host($a)->buffer->toString();
    // on the device: the token of run s is the input of run s + 1, the next run queued before the token is read
    $a = $zero();
    $tk = [Buffer::fromString(pack('q', 0))->view(DType::Int64, [1])->to($dev), Buffer::fromString(pack('q', 0))->view(DType::Int64, [1])->to($dev)];
    $was = Skein\defer_runs(true);
    $p->computeInto($g, ['next' => $tk[0], 'out.acc' => $a], ['tokens' => Buffer::fromString(pack('q', 7))->view(DType::Int64, [1, 1]), 'acc' => $a]);
    $got = [];
    for ($s = 0; $s < 24; $s++) {
        if ($s + 1 < 24) $p->computeInto($g, ['next' => $tk[($s + 1) % 2], 'out.acc' => $a], ['tokens' => $tk[$s % 2]->buffer->view(DType::Int64, [1, 1]), 'acc' => $a]);
        $got[] = (int)$tk[$s % 2]->to(CpuDevice::get())[0];
    }
    Skein\defer_runs($was);
    $gotAcc = $host($a)->buffer->toString();
    $bad = [];
    if ($got !== $want) $bad[] = 'tokens ' . json_encode($got) . ' (want ' . json_encode($want) . ')';
    if ($gotAcc !== $wantAcc) $bad[] = 'the state differs';
    // a device token the host wrote: checked before the run reads it
    $badTok = Buffer::fromString(pack('q', 5000))->view(DType::Int64, [1])->to($dev);
    try {
        $p->computeInto($g, ['next' => $tk[0], 'out.acc' => $a], ['tokens' => $badTok->buffer->view(DType::Int64, [1, 1]), 'acc' => $a]);
        $bad[] = 'token 5000: no error';
    } catch (ValueError $e) {
        if (!str_contains($e->getMessage(), 'out of range for an axis of 1000')) $bad[] = 'token 5000: ' . $e->getMessage();
    }
    $ok[] = $bad ? "$d: " . implode('; ', $bad) : null;
}
echo implode("\n", array_filter($ok)) ?: 'every device: the same tokens and state; a token written by the host checked', "\n";
?>
--EXPECT--
every device: the same tokens and state; a token written by the host checked
