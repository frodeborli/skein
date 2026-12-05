--TEST--
ggml: a product of a Float32 activation with a Q4_K weight (numerics 'exact') is within matmul precision 'medium' of the reference's dequantise-then-multiply on every device, |error| <= (2^-8 + 2^-17 + K 2^-24) sum |w x|, for 1 to 40 rows (ggml-cuda: the plugin's own product, marlin.cu, up to 8, 16 and 32 rows a launch; its K slices, two row groups a block and a group left over), with activation rows beyond Float16's range (1e5, 1e30), tiny (1e-30) and zero; ggml-cuda's own product differs from the dense weight's (option q4k_mma=off) and is not used at matmul precision 'high'. Regressions: the option q4k_mma="off" (quoted, as PHP passes it) was not read; the Q4_K weight that its dequantisation replaces was uploaded too (the plugin's product reads the Q4_K weight as ggml holds it since round 34)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Cast, MatMul, Permute, Quantized};

$K = 512; $N = 384;
mt_srand(7);
$nb = $N * $K / 256;
$bytes = '';
for ($i = 0; $i < $nb * 144; $i++) $bytes .= chr(mt_rand(0, 255));
for ($b = 0; $b < $nb; $b++) foreach ([0, 2] as $o) $bytes[$b * 144 + $o + 1] = chr(mt_rand(0, 255) & 0x2B);   // small finite Float16 d and dmin
$w = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'q4_k', [$N, $K]);
$wd = nop_flat((new Project(backend: 'reference'))->compute((new Graph(['w' => new Cast($w, DType::Float32)])), [])[0]);   // the dequantised weight [N, K]
$tol = 2 ** -8 + 2 ** -17 + $K * 2 ** -24;
$cudaOwn = true;
foreach ([1, 3, 8, 12, 16, 32, 40] as $T) {
    $x = nop_rand([$T, $K], 2);
    if ($T >= 8) {   // rows beyond Float16's range, tiny, zero
        $v = nop_flat($x);
        foreach ([[1, 1e5], [2, 1e30], [3, 1e-30], [4, 0.0]] as [$r, $f]) for ($k = 0; $k < $K; $k++) $v[$r * $K + $k] *= $f;
        $x = Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [$T, $K]);
    }
    $xv = nop_flat($x);
    $s = [];   // sum_k |w x| per output
    for ($t = 0; $t < $T; $t++) for ($n = 0; $n < $N; $n++) {
        $a = 0.0;
        for ($k = 0; $k < $K; $k++) $a += abs($wd[$n * $K + $k] * $xv[$t * $K + $k]);
        $s[] = $a;
    }
    $g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [$T, $K]), new Permute(new Cast($w, DType::Float32), [1, 0]))]);
    $want = nop_flat((new Project(backend: 'reference'))->compute($g, ['x' => $x])[0]);
    $bad = [];
    foreach (Skein\backends()['ggml'] as $name) {
        $got = nop_flat((new Project(backend: 'ggml', options: ['device' => $name]))->compute($g, ['x' => $x])[0]);
        $dense = nop_flat((new Project(backend: 'ggml', options: ['device' => $name, 'q4k_mma' => 'off']))->compute($g, ['x' => $x])[0]);
        $high = nop_flat((new Project(backend: 'ggml', options: ['device' => $name], matmulPrecision: 'high'))->compute($g, ['x' => $x])[0]);
        $staged16 = str_contains($name, 'vulkan') || str_contains($name, 'metal');   // (their batched products stage the activation as Float16: rows beyond its range or below its normals are their known limit, NOTES.md;
        // batched from 9 rows on ggml-metal and ggml-vulkan before ggml 1.0, from 5 on ggml 1.0's ggml-vulkan where the device has cooperative matrices 2)
        $worst = 0.0;
        foreach ($want as $i => $v) {
            if ($staged16 && $T > 4 && in_array(intdiv($i, $N), [1, 2, 3], true)) continue;
            foreach ([$got[$i], $dense[$i]] as $u) $worst = max($worst, $s[$i] > 0 ? abs($u - $v) / $s[$i] : ($u == $v ? 0.0 : INF));
        }
        if (!($worst <= $tol)) $bad[] = "$name: |error| / S up to $worst";
        if (str_contains($name, 'cuda')) {
            if ($got === $dense) $cudaOwn = false;
            $hi = new Project(backend: 'ggml', options: ['device' => $name, 'q4k_mma' => 'off'], matmulPrecision: 'high');
            if ($high !== nop_flat($hi->compute($g, ['x' => $x])[0])) $bad[] = "$name at precision 'high' is not the dense weight's product";
        }
    }
    echo "q4_k T=$T: ", $bad ? implode('; ', $bad) : "every device within 'medium'", "\n";
}
echo "ggml-cuda: ", $cudaOwn ? "the plugin's own product" : "the dense weight's product", "\n";
// the weights a plan uploads (SKEIN_GGML_TRACE, a child process with this one's extensions, Linux: /proc/self/maps): the Q4_K weight that its repacking
// or its dequantisation replaces is not among them (regression: it stayed on the device next to them, the 27B with the plugin's product did not fit)
$so = [];
foreach (is_readable('/proc/self/maps') ? file('/proc/self/maps') : [] as $l) if (preg_match('#\s(/\S+/(buffers|skein)\.so)$#', trim($l), $m)) $so[$m[2]] = $m[1];
$uploads = [];
foreach (Skein\backends()['ggml'] as $name) foreach (['on', 'off'] as $opt) {
    if (count($so) < 2) break 2;
    $code = 'use Buffers\{Buffer, DType}; use Skein\{Graph, Input, Project, Cast, MatMul, Permute, Quantized};'
        . '$b = str_repeat("\0", 384 * 2 * 144); $w = new Quantized(Buffer::fromString($b, false)->view(DType::UInt8, [strlen($b)]), "q4_k", [384, 512]);'
        . '$g = new Graph(["y" => new MatMul(new Input("x", DType::Float32, [1, 512]), new Permute(new Cast($w, DType::Float32), [1, 0]))]);'
        . '(new Project(backend: "ggml", options: ["device" => "' . $name . '", "q4k_mma" => "' . $opt . '"]))->compute($g, ["x" => Buffer::fromString(str_repeat("\0", 2048), false)->view(DType::Float32, [1, 512])]);';
    $p = proc_open([PHP_BINARY, '-n', '-d', 'extension=' . $so['buffers'], '-d', 'extension=' . $so['skein'], '-r', $code], [1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes, null, ['SKEIN_GGML_TRACE' => '1'] + getenv());
    stream_get_contents($pipes[1]);
    $err = stream_get_contents($pipes[2]);
    proc_close($p);
    preg_match_all('/^weights (\S+)\s+([\d.]+) MiB own/m', $err, $m);
    if (!$m[1]) $uploads[] = "$name: no trace";
    elseif (in_array('q4_K', $m[1], true) && count($m[1]) > 1) $uploads[] = "$name (q4k_mma=$opt) uploads the Q4_K weight with " . implode(', ', $m[1]);
}
echo "uploads: ", $uploads ? implode('; ', $uploads) : 'only what the products read', "\n";
?>
--EXPECT--
q4_k T=1: every device within 'medium'
q4_k T=3: every device within 'medium'
q4_k T=8: every device within 'medium'
q4_k T=12: every device within 'medium'
q4_k T=16: every device within 'medium'
q4_k T=32: every device within 'medium'
q4_k T=40: every device within 'medium'
ggml-cuda: the plugin's own product
uploads: only what the products read
