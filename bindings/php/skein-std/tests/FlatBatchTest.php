<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use function Skein\models\load;

/** (compiler 4, item 1+4) a model's flat decoder (flatDecoder(): every sequence's tokens in one row) on $p against its slot decoder (decoder()
 *  with slots, one sequence a call) on the reference backend: two sequences of 7 and 3 prompt tokens in slots 1 and 3 of 5, padding rows at the spare slot 4, then three
 *  decode steps of both together. Returns the largest difference of the logits. $padSlot: the padding rows' slot (default the spare one) */
function flat_against_slots(string $dir, Skein\Project $p, ?int $padSlot = null, array $settings = []): float
{
    $m = load($dir, project: $p, settings: $settings);
    $ref = Skein\internal\reference();
    $mr = load($dir, project: $ref);
    [$R, $P, $max] = [4, 5, 32];
    $flat = $m->flatDecoder($max, $R, $P)->withDimensions(['tokens' => 16]);
    $slot = $mr->decoder($max, true, 0, $P);
    $spec = [];
    foreach ($m->stateSpec($max) as $n => [$dt, $sh]) { $sh[0] = $P; $spec[$n] = [$dt, $sh]; }
    [$sf, $ss] = [$m->newState($max, $spec, []), $mr->newState($max, $spec, [])];
    $host = fn($t) => $t->to(Buffers\CpuDevice::get())->toArray();
    $seqs = [['slot' => 1, 'toks' => [5, 17, 3, 42, 8, 99, 1], 'pos' => 0], ['slot' => 3, 'toks' => [23, 7, 61], 'pos' => 0]];
    $worst = 0.0;
    for ($round = 0; $round < 4; $round++) {
        $toks = $tpos = $pos = $sl = $last = []; $st = [0];
        foreach ($seqs as $s) {
            foreach ($s['toks'] as $i => $t) { $toks[] = $t; $tpos[] = $s['pos'] + $i; }
            $pos[] = $s['pos']; $sl[] = $s['slot']; $st[] = count($toks); $last[] = count($toks) - 1;
        }
        for ($r = count($seqs); $r < $R; $r++) { $pos[] = 0; $sl[] = $padSlot ?? $P - 1; $st[] = count($toks); $last[] = 0; }
        $N = count($toks);
        $res = array_combine(array_keys($flat->outputs), $p->compute($flat, ['tokens' => I($toks, [1, $N]), 'tpos' => I($tpos, [1, $N]), 'positions' => I($pos), 'slots' => I($sl), 'starts' => I($st), 'last' => I($last)] + $sf));
        $lf = $host($res['logits']);
        foreach (array_keys($sf) as $k) $sf[$k] = $res["out.$k"];
        foreach ($seqs as $j => $s) {
            $n = count($s['toks']);
            $r2 = array_combine(array_keys($slot->outputs), $ref->compute($slot, ['tokens' => I($s['toks'], [1, $n]), 'positions' => I([$s['pos']]), 'slots' => I([$s['slot']])] + $ss));
            foreach (array_keys($ss) as $k) $ss[$k] = $r2["out.$k"];
            $ls = $host($r2['logits'])[0];
            foreach ($ls as $v => $x) $worst = max($worst, abs($x - $lf[$j][$v]));
            $seqs[$j]['pos'] += $n;
            $seqs[$j]['toks'] = [array_search(max($ls), $ls)];
        }
    }
    return $worst;
}

$flatTargets = ['reference', 'ggml-cpu:0'];   // (ggml-cuda: the plugin's own kernels of the flat forms: varlen attention, the slot kernels of the gated delta rule and the convolution)
if (in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) $flatTargets[] = 'ggml-cuda:0';
foreach ($flatTargets as $backend) {
    t("flat batch (compiler 4, item 1+4): llama-tiny's flat decoder of two sequences (7 and 3 prompt tokens, then three decode steps together) gives each sequence the logits its own slot decoder gives on the reference backend, on $backend", function () use ($backend) {
        $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
        $d = flat_against_slots(__DIR__ . '/data/llama-tiny', $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : []);
        check($d <= 1e-5, sprintf('largest difference %.2e', $d));
    });
    t("flat batch (compiler 4, item 1+4): the padding rows point at the pools' spare row; pointed at a real sequence's slot, their unchanged write-back undoes that sequence's own (its logits go wrong), on $backend", function () use ($backend) {
        $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
        $set = $backend !== 'reference' ? ['matmulPrecision' => 'high'] : [];
        $spare = flat_against_slots(__DIR__ . '/data/llama-tiny', $p, null, $set);
        $bad = flat_against_slots(__DIR__ . '/data/llama-tiny', $p, 1, $set);
        check($spare <= 1e-5 && $bad > 1e-2, sprintf('spare row %.2e, at slot 1 %.2e', $spare, $bad));
    });
    t("flat batch (compiler 4, item 1+4): qwen3_5-tiny's flat decoder (gated delta rule, short convolution and attention layers over the flat batch) gives each sequence the logits its own slot decoder gives on the reference backend, on $backend", function () use ($backend) {
        $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
        $d = flat_against_slots(__DIR__ . '/data/qwen3_5-tiny', $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : []);   // (ggml: Float32 products, as ModelsTest's mload())
        check($d <= 1e-4, sprintf('largest difference %.2e', $d));
    });
}
