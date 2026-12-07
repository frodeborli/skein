--TEST--
ggml-cuda (ternary round 3): a block-quantised table only looked up in (a GGUF file's token embeddings: Q8_0 here, 66 MiB) is read where it is in host memory, mapped for the device, and ggml-cuda's get_rows dequantises the rows it takes: no lookup front on the host (before, its rows were looked up there, and a token on the device was read back for every run: a decode loop queued on the device waited for each step); the rows as the reference backend's dequantisation, for token ids in host memory and on the device, in a loop of deferred runs whose token stays on the device
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Take, Cast, Reshape, Quantized, Arange, Equal, Max, Neg, Where};
// the next token: the first largest value's index of the row (skein-std's Argmax), below $H
function first($x, int $n) { $idx = new Reshape(new Arange(0, $n, 1, DType::Int32), [1, $n]); return new Cast(new Neg(new Max(new Neg(new Where(new Equal($x, new Max($x, -1, true)), $idx, $n)), -1)), DType::Int64); }
$V = 32000; $H = 2048;                          // Q8_0: 34 bytes a block of 32, 2176 bytes a row: 69.6 MB
$blocks = '';
for ($b = 0; $b < 64; $b++) { $q = ''; for ($i = 0; $i < 32; $i++) $q .= chr(($b * 7 + $i * 13) & 0xff); $blocks .= pack('v', 0x2000 + $b * 3) . $q; }   // small finite Float16 scales
$row = str_repeat($blocks, intdiv($H / 32, 64));
$bytes = '';
for ($r = 0; $r < $V; $r++) $bytes .= substr($row, ($r * 34) % strlen($row)) . substr($row, 0, ($r * 34) % strlen($row));   // each row its own rotation
$tab = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'q8_0', [$V, $H]);
$tok = new Input('tokens', DType::Int64, [1, 1]);
$x = new Reshape(new Take(new Cast($tab, DType::Float32), $tok, 0), [1, $H]);
$g = new Graph(['x' => $x, 'next' => new Reshape(first($x, $H), [1])]);
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$r = new Project(backend: 'reference');
$t = fn(int $i) => Buffer::fromString(pack('q', $i))->view(DType::Int64, [1, 1]);
$bad = [];
foreach ([0, 17, $V - 1] as $i) {
    [$a] = $p->compute($g, ['tokens' => $t($i)]);
    [$b] = $r->compute($g, ['tokens' => $t($i)]);
    if ($a->to(CpuDevice::get())->buffer->toString() !== $b->buffer->toString()) $bad[] = "row $i differs from the reference";
}
$st = $p->stats($g)['plans'][0];
echo 'lookups on the host: ', count($st['lookups'] ?? []), "\n";
// the token on the device: each run reads the last one's, queued while it computes
$dev = new Skein\ggml\Device('ggml-cuda:0');
$tk = [Buffer::fromString(pack('q', 5))->view(DType::Int64, [1])->to($dev), Buffer::fromString(pack('q', 0))->view(DType::Int64, [1])->to($dev)];
$xo = Buffer::fromString(str_repeat("\0", 4 * $H))->view(DType::Float32, [1, $H])->to($dev);
$want = []; $i = 5;
for ($s = 0; $s < 6; $s++) { $want[] = $i = (int)$r->compute($g, ['tokens' => $t($i)])[1][0]; }
$was = Skein\defer_runs(true);
$got = [];
for ($s = 0; $s < 6; $s++) {
    $p->computeInto($g, ['x' => $xo, 'next' => $tk[($s + 1) % 2]], ['tokens' => $tk[$s % 2]->buffer->view(DType::Int64, [1, 1])]);
    if ($s > 0) $got[] = (int)$tk[$s % 2]->to(CpuDevice::get())[0];
}
$got[] = (int)$tk[0]->to(CpuDevice::get())[0];
Skein\defer_runs($was);
if ($got !== $want) $bad[] = 'the loop on the device: ' . json_encode($got) . ' (want ' . json_encode($want) . ')';
echo $bad ? implode("\n", $bad) : 'rows and the loop as the reference', "\n";
?>
--EXPECT--
lookups on the host: 0
rows and the loop as the reference
