--TEST--
ggml: a residual add read by an RMS norm as one kernel on ggml-cuda (round 96; the plugin's rule, with fusion into generated kernels off: SKEIN_FUSE=0, as fusion forms the same group itself, a graph rule: any Float32 add of two values of one shape that an rms_norm reads first): the norm and the sum (read again later) are the same bits as the add and the norm apart (the plan option add_norm: off), rows of fewer and of more than 1024 values, with and without a weight (plain, offset 1 + w), and as the reference backend within the norm's contract
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--ENV--
SKEIN_FUSE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Add, Mul, RmsNorm, Tanh};
$F = function (int $n, float $s) { $v = []; for ($i = 0; $i < $n; $i++) $v[] = sin($i * 0.731 + $s) * (1 + ($i % 17) * 0.1); return $v; };
$bad = [];
foreach ([[3, 5120], [2, 512], [7, 1024]] as [$R, $H]) foreach (['none', 'plain', 'offset'] as $wk) {
    $x = new Input('x', DType::Float32, [$R, $H]); $r = new Input('r', DType::Float32, [$R, $H]);
    $w = Buffer::fromString(pack('g*', ...$F($H, 3.0)))->view(DType::Float32, [$H]);
    $sum = new Add(new Tanh($x), $r);   // (the add of two computed values)
    $n = $wk === 'none' ? new RmsNorm($sum, null, 1e-6) : new RmsNorm($sum, $w, 1e-6, $wk === 'offset');
    $g = new Graph(['n' => $n, 'next' => new Add($sum, new Mul($n, 0.5))]);   // (the sum read again after the norm: the residual stream)
    $in = ['x' => Buffer::fromString(pack('g*', ...$F($R * $H, 1.0)))->view(DType::Float32, [$R, $H]), 'r' => Buffer::fromString(pack('g*', ...$F($R * $H, 2.0)))->view(DType::Float32, [$R, $H])];
    $ref = (new Project(backend: 'reference'))->compute($g, $in);
    foreach (Skein\backends()['ggml'] as $d) {
        if (!str_starts_with($d, 'ggml-cuda')) continue;
        $own = 0;
        $get = function (array $o = []) use ($g, $in, $d, &$own) { $p = new Project(backend: 'ggml', options: ['device' => $d] + $o); $r = array_map(fn($t) => $t->to(CpuDevice::get())->buffer->toString(), $p->compute($g, $in)); $own = $p->stats($g)['plans'][0]['backend_info']['own_nodes']; return $r; };
        $fused = $get();
        $ownFused = $own;
        $apart = $get(['add_norm' => 'off']);
        if ($ownFused !== $own + 1) $bad[] = "$d [$R, $H] $wk: not fused (own nodes $ownFused, with add_norm off $own)";   // (the tanh may be an own node too: tanh_exact.phpt)
        if ($fused !== $apart) $bad[] = "$d [$R, $H] $wk: not the same bits as the add and the norm apart";
        foreach ([0, 1] as $o) {
            $a = unpack('g*', $fused[$o]); $b = unpack('g*', $ref[$o]->buffer->toString()); $e = 0.0;
            foreach ($a as $q => $val) $e = max($e, abs($val - $b[$q]) / max(1.0, abs($b[$q])));
            if ($e > 1e-5) $bad[] = "$d [$R, $H] $wk output $o: $e from the reference";
        }
    }
}
echo $bad ? implode("\n", $bad) : 'the same bits as apart; as the reference', "\n";
?>
--EXPECT--
the same bits as apart; as the reference
