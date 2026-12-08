<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* Every named operation on random inputs: a backend's result (its kernel where it claims the operation, else the decomposition it compiles)
 * against the reference backend (the decomposition, the definition), within the operation's numerical contract. Used by ggml/named_ops.phpt.
 * named_ops_check($targets) prints one line per case that is out of tolerance, then a summary. */
require_once __DIR__ . '/matmul_bound.inc';
use Buffers\{Buffer, DType, Tensor};
const ROPE_TOL = 1e-6 * (1 + 4096) * 1.19;   /* rope(): a kernel computing its own angles: 1e-6 (1 + position) attn_factor max|x| (op_schema("rope")), positions up to 4096 here */
use Skein\{Graph, Input};
use Skein\{Arange, Attention, AttentionKv, Cast, CausalConv1d, Contiguous, Exp, GatedDeltaRule, Gelu, SsmScan, LayerNorm, Less, MatMulNbits, Neg, Reshape, RmsNorm, Rope, RopeTables, Sigmoid, Silu, Softmax, Softplus};

function nop_rand(array $shape, float $scale = 1.0, ?DType $dt = null): Tensor
{
    $n = array_product($shape);
    $v = [];
    for ($i = 0; $i < $n; $i++) $v[] = (mt_rand() / mt_getrandmax() - 0.5) * 2 * $scale;
    $t = Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape);
    return $dt === null || $dt === DType::Float32 ? $t : (new Cast($t, $dt))->compute();
}

function nop_flat($t): array
{
    $t = $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get());
    $t = (new Contiguous(new Cast($t, DType::Float64)))->compute();   /* NaN and infinities too (JSON has none) */
    return array_values(unpack('e*', $t->buffer->toString()));
}

/** the cases: name => [inputs, fn(array $inputs as Inputs): list of results, relative tolerance (of the largest magnitude) per dtype class] */
function nop_cases(): array
{
    mt_srand(17);
    $c = [];
    $f16 = DType::Float16;
    foreach ([DType::Float32, $f16] as $dt) {
        $t = $dt === $f16 ? 4e-3 : 2e-6;
        $n = $dt->name;
        foreach ([[false, false], [true, false], [false, true]] as [$off, $before])
            $c["rms_norm $n offset=" . (int)$off . " before=" . (int)$before] = [['x' => nop_rand([2, 3, 64], 2, $dt), 'w' => nop_rand([64])], fn($i) => [new RmsNorm($i['x'], $i['w'], 1e-6, $off, $before)], $dt === $f16 && $before ? 8e-3 : $t];
        $c["layer_norm $n"] = [['x' => nop_rand([3, 48], 2, $dt), 'w' => nop_rand([48]), 'b' => nop_rand([48])], fn($i) => [new LayerNorm($i['x'], $i['w'], $i['b'])], $t];
        $c["softmax $n"] = [['x' => nop_rand([4, 33], 4, $dt)], fn($i) => [new Softmax($i['x'], -1)], $t];
        $c["silu $n"] = [['x' => nop_rand([5, 40], 4, $dt)], fn($i) => [new Silu($i['x'])], $t];
        $c["gelu $n"] = [['x' => nop_rand([5, 40], 4, $dt)], fn($i) => [new Gelu($i['x']), new Gelu($i['x'], true)], $t];
        $c["softplus $n"] = [['x' => nop_rand([5, 40], 25, $dt)], fn($i) => [new Softplus($i['x'])], $t];
        $c["rope $n"] = [['x' => nop_rand([1, 2, 3, 16], 1, $dt), 'c' => nop_rand([3, 8]), 's' => nop_rand([3, 8])],
            fn($i) => [new RopeTables($i['x'], $i['c'], $i['s'], 8), new RopeTables($i['x'], $i['c'], $i['s'], 8, true)], $t];
        foreach ([[0, false], [0, true], [32, false]] as [$rd, $il])   /* positions up to 4096, with and without factors */
            $c["rope $n rd=$rd il=" . (int)$il] = [['x' => nop_rand([1, 4, 5, 64], 1, $dt), 'p' => Buffer::fromString(pack('q*', 0, 7, 513, 1000, 4096))->view(DType::Int64, [5]),
                'f' => Buffer::fromString(pack('g*', ...array_map(fn($k) => 1.0 + $k / 7, range(0, ($rd ?: 64) / 2 - 1))))->view(DType::Float32, [($rd ?: 64) / 2])],
                fn($i) => [new Rope($i['x'], $i['p'], 500000.0, $rd, $il), new Rope($i['x'], $i['p'], 10000.0, $rd, $il, ['freq_factors' => $i['f'], 'attn_factor' => 1.19])], $dt === $f16 ? 8e-3 : ROPE_TOL];
        /* one head of 512 features (an SD VAE's attention): a head dimension ggml-cuda's flash attention lists, but not with Float32 keys (round 53) */
        $c["attention $n D=512"] = [['q' => nop_rand([1, 1, 6, 512], 1, $dt), 'k' => nop_rand([1, 1, 9, 512], 1, $dt), 'v' => nop_rand([1, 1, 9, 512], 1, $dt)], fn($i) => [new Attention($i['q'], $i['k'], $i['v'])], $dt === $f16 ? 8e-3 : 1e-3];
        $c["attention $n"] = [['q' => nop_rand([1, 4, 3, 16], 1, $dt), 'k' => nop_rand([1, 2, 5, 16], 1, $dt), 'v' => nop_rand([1, 2, 5, 8], 1, $dt)],
            fn($i) => [new Attention($i['q'], $i['k'], $i['v']), new Attention($i['q'], $i['k'], $i['v'], new Less(new Reshape(new Arange(0, 3), [3, 1]) + 2, new Reshape(new Arange(0, 5), [1, 5])))], $dt === $f16 ? 8e-3 : 1e-3];
        $c["attention $n causal"] = [['q' => nop_rand([1, 4, 3, 16], 1, $dt), 'k' => nop_rand([1, 2, 5, 16], 1, $dt), 'v' => nop_rand([1, 2, 5, 8], 1, $dt)],
            fn($i) => [new Attention($i['q'], $i['k'], $i['v'], null, null, true), new Attention($i['q'], $i['k'], $i['v'], new Less(2, new Reshape(new Arange(0, 5), [1, 5])), null, true),
                new Attention($i['q'], $i['q'], $i['q'], null, 0.3, true)], $dt === $f16 ? 8e-3 : 1e-3];
        foreach ([1, 3] as $T)
            $c["attention_kv $n T=$T"] = [['q' => nop_rand([1, $T, 4 * 16], 1, $dt), 'k' => nop_rand([1, $T, 2 * 16], 1, $dt), 'v' => nop_rand([1, $T, 2 * 16], 1, $dt),
                'kc' => nop_rand([1, 2, 12, 16], 1, $dt), 'vc' => nop_rand([1, 2, 12, 16], 1, $dt), 'pos' => Buffer::fromString(pack('q', 4))->view(DType::Int64, [1])],
                fn($i) => array_values((new AttentionKv($i['q'], $i['k'], $i['v'], $i['kc'], $i['vc'], $i['pos'], 4, 2))->results), $dt === $f16 ? 8e-3 : 1e-3];
        foreach ([1, 3] as $T)   /* the caches by positions [B, MAX, Hk, D] (llama.cpp's layout): the same meaning */
            $c["attention_kv $n T=$T positions"] = [['q' => nop_rand([1, $T, 4 * 16], 1, $dt), 'k' => nop_rand([1, $T, 2 * 16], 1, $dt), 'v' => nop_rand([1, $T, 2 * 16], 1, $dt),
                'kc' => nop_rand([1, 12, 2, 16], 1, $dt), 'vc' => nop_rand([1, 12, 2, 16], 1, $dt), 'pos' => Buffer::fromString(pack('q', 4))->view(DType::Int64, [1])],
                fn($i) => array_values((new AttentionKv($i['q'], $i['k'], $i['v'], $i['kc'], $i['vc'], $i['pos'], 4, 2, null, 0, 'positions'))->results), $dt === $f16 ? 8e-3 : 1e-3];
        foreach ([[1, 3], [3, 3], [3, 1]] as [$T, $w])   /* the token at 4 + i sees the keys 4 + i - w + 1 .. 4 + i (w = 1: itself only) */
            $c["attention_kv $n T=$T window=$w"] = [['q' => nop_rand([1, $T, 4 * 16], 1, $dt), 'k' => nop_rand([1, $T, 2 * 16], 1, $dt), 'v' => nop_rand([1, $T, 2 * 16], 1, $dt),
                'kc' => nop_rand([1, 2, 12, 16], 1, $dt), 'vc' => nop_rand([1, 2, 12, 16], 1, $dt), 'pos' => Buffer::fromString(pack('q', 4))->view(DType::Int64, [1])],
                fn($i) => array_values((new AttentionKv($i['q'], $i['k'], $i['v'], $i['kc'], $i['vc'], $i['pos'], 4, 2, null, $w))->results), $dt === $f16 ? 8e-3 : 1e-3];
        foreach ([[1, 8], [5, 8], [1, 16], [5, 16]] as [$T, $dv])
            $c["gated_delta_rule $n T=$T dv=$dv"] = [['q' => nop_rand([1, $T, 2, 16], 1, $dt), 'k' => nop_rand([1, $T, 2, 16], 1, $dt), 'v' => nop_rand([1, $T, 4, $dv], 1, $dt),
                'g' => nop_rand([1, $T, 4], 0.5), 'b' => nop_rand([1, $T, 4], 0.5), 's' => nop_rand([1, 4, 16, $dv], 0.3)],
                fn($i) => array_values((new GatedDeltaRule($i['q'], $i['k'], $i['v'], new Neg(new Exp($i['g'])), new Sigmoid($i['b']), $i['s']))->results), 1e-4];
        foreach ([1, 3] as $T)
            $c["causal_conv1d $n T=$T"] = [['x' => nop_rand([1, $T, 24], 2, $dt), 's' => nop_rand([1, 24, 3], 2, $dt), 'w' => nop_rand([24, 4], 1, $dt)],
                fn($i) => array_values((new CausalConv1d($i['x'], $i['s'], $i['w'], true))->results), $t];
    }
    foreach ([[1, 1], [1, 5], [2, 1], [2, 3]] as [$B, $T])   /* the Mamba2 recurrence: 4 heads of 16 over 2 groups of 128 states */
        $c["ssm_scan Float32 B=$B T=$T"] = [['x' => nop_rand([$B, $T, 4, 16], 1), 'dt' => nop_rand([$B, $T, 4], 1), 'a' => nop_rand([4], 0.7), 'b' => nop_rand([$B, $T, 2, 128], 1), 'c' => nop_rand([$B, $T, 2, 128], 1), 's' => nop_rand([$B, 4, 16, 128], 0.5)],
            fn($i) => array_values((new SsmScan($i['x'], $i['dt'], new Neg(new Exp($i['a'])), $i['b'], $i['c'], $i['s']))->results), 1e-4];
    $nb = ''; for ($i = 0; $i < 16 * 64 / 2; $i++) $nb .= chr(mt_rand(0, 255));
    $zb = ''; for ($i = 0; $i < 16 * 2 / 2; $i++) $zb .= chr(mt_rand(0, 255));
    $W = Buffer::fromString($nb, false)->view(DType::UInt4, [16, 64]);
    $Z = Buffer::fromString($zb, false)->view(DType::UInt4, [16, 2]);
    foreach ([DType::Float32, $f16] as $dt) {
        $S = nop_rand([16, 2], 0.05, $dt);
        foreach ([1, 3] as $T)
            $c["matmul_nbits {$dt->name} T=$T"] = [['x' => nop_rand([1, $T, 64], 1, $dt)], fn($i) => [new MatMulNbits($i['x'], $W, $S, $Z, 16, 64, 32), new MatMulNbits($i['x'], $W, $S, null, 16, 64, 32)], $dt === $f16 ? 8e-3 : 1e-5];
    }
    return $c;
}

/** $targets: label => [backend, options]; $known: "case@target" pairs of a known defect of a backend (reported, not counted) */
function named_ops_check(array $targets, array $known = []): void
{
    $bad = 0; $n = 0; $kn = 0;
    foreach (nop_cases() as $name => [$in, $fn, $tol]) {
        $I = [];
        foreach ($in as $k => $t) $I[$k] = new Input($k, $t->dtype, $t->shape->toArray());
        $outs = $fn($I);
        $g = new Graph(array_combine(array_map(fn($k) => "o$k", array_keys($outs)), $outs));
        $want = array_map('nop_flat', (new Skein\Project(backend: 'reference'))->compute($g, $in));
        foreach ($targets as $label => [$be, $opts]) {
            if (in_array("$name@$label", $known, true)) { $kn++; continue; }
            $n++;
            try { $got = array_map('nop_flat', (new Skein\Project(backend: $be, options: $opts))->compute($g, $in)); }
            catch (Throwable $e) { if (str_contains($e->getMessage(), 'at matmul precision')) continue;   /* (declined by the precision contract: ggml-metal's batched Float32 products) */
                $bad++; echo "$name on $label: ", get_class($e), ': ', substr($e->getMessage(), 0, 200), "\n"; continue; }
            foreach ($want as $k => $w) {
                $scale = max(1e-30, max(array_map('abs', $w)));
                $d = 0.0;
                foreach ($w as $j => $v) $d = max($d, is_nan($got[$k][$j]) !== is_nan($v) ? INF : (is_nan($v) ? 0.0 : abs($v - $got[$k][$j])));
                if (!($d <= $tol * $scale)) { $bad++; printf("%s on %s: result %d differs by %.3g (tolerance %.3g of the largest %.3g)\n", $name, $label, $k, $d, $tol, $scale); }
            }
        }
    }
    echo $bad ? "$bad of $n cases out of tolerance\n" : "every case within the contract\n";
    if ($kn) echo "($kn known defects not run)\n";
}
