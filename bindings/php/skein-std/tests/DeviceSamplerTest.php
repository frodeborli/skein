<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\models\Sampler;

/* round 96: the device's sampler (Sampler::deviceGraph(), the Generator's when it samples on ggml-cuda) against the host Sampler's rule on fixed
 * logits. Per setting of temperature, top_k, top_p and min_p: the host rule's exact probabilities (the candidates within 20 / temperature, top_k,
 * min_p, the smallest prefix reaching top_p); then per uniform number u (Sampler::uniform() of one seed) the device's token against the host's
 * inverse CDF in the same order (vocabulary order without a sort, best first with one): the same token unless u falls within 1e-5 of a boundary;
 * no token outside the host's candidates; the distribution (the ten likeliest and the rest) within 0.06 total variation of the host's */
t('device sampler: temperature, top_k, top_p and min_p as the host Sampler', function () {
    $devs = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => str_starts_with($d, 'ggml-cuda')));
    if (!$devs) { echo "     (skipped: no ggml-cuda device)\n"; return; }
    $V = 2000;
    $l = []; for ($i = 0; $i < $V; $i++) $l[] = 4.0 * sin($i * 1.37) + ($i % 97 === 0 ? 3.0 : 0.0);
    $logits = Buffer::fromString(pack('g*', ...$l))->view(DType::Float32, [1, $V]);
    $p = new Skein\Project(backend: 'ggml', options: ['device' => $devs[0]]);
    $rule = function (float $T, float $tp, int $tk, float $mp) use ($l): array {   // Sampler::sample()'s rule: probabilities best first
        $max = max($l); $cand = [];
        foreach ($l as $i => $v) if ($v >= $max - 20.0 * $T) $cand[$i] = $v;
        arsort($cand);
        if ($tk > 0) $cand = array_slice($cand, 0, $tk, true);
        $probs = []; $z = 0.0;
        foreach ($cand as $i => $v) { $q = exp(($v - $max) / $T); if ($q < $mp) break; $z += $probs[$i] = $q; }
        $keep = []; $cum = 0.0;
        foreach ($probs as $i => $q) { $keep[$i] = $q; $cum += $q / $z; if ($tp < 1.0 && $cum >= $tp) break; }
        $s = array_sum($keep);
        return array_map(fn($q) => $q / $s, $keep);
    };
    foreach ([[1.0, 1.0, 0, 0.0], [1.3, 1.0, 0, 0.05], [0.7, 1.0, 40, 0.0], [1.0, 0.9, 0, 0.0], [0.8, 0.95, 50, 0.01]] as [$T, $tp, $tk, $mp]) {
        $s = new Sampler($T, $tp, $tk, 12345, $mp);
        $what = "T $T top_p $tp top_k $tk min_p $mp";
        $want = $rule($T, $tp, $tk, $mp);
        $order = $want;
        if (!$s->sorts()) ksort($order);   // (without a sort: the inverse CDF in vocabulary order)
        $g = Sampler::deviceGraph($V, $s->sorts());
        $in = ['logits' => $logits, 'sampling' => Buffer::fromString(pack('g*', ...$s->params($V)))->view(DType::Float32, [4])];
        $n = 2000; $got = []; $differ = 0;
        for ($c = 0; $c < $n; $c++) {
            $u = Sampler::uniform($s->seed, $c);
            $tok = (int)$p->compute($g, $in + ['u' => Buffer::fromString(pack('g', $u))->view(DType::Float32, [1, 1])])[0]->to(Buffers\CpuDevice::get())[0];
            check(isset($want[$tok]), "$what: token $tok is not a candidate of the host's rule");
            $got[$tok] = ($got[$tok] ?? 0) + 1;
            $acc = 0.0; $host = null; $near = false;
            foreach ($order as $i => $q) { $acc += $q; if (abs($acc - $u) < 1e-5) $near = true; if ($host === null && $acc >= $u) $host = $i; }
            if ($tok !== $host && !$near) $differ++;
        }
        check($differ === 0, "$what: $differ of $n draws differ from the host's inverse CDF");
        $top = array_slice(array_keys($want), 0, 10);
        $tv = 0.0; $restW = 1.0; $restG = $n;
        foreach ($top as $i) { $tv += abs($want[$i] - ($got[$i] ?? 0) / $n); $restW -= $want[$i]; $restG -= $got[$i] ?? 0; }
        $tv = ($tv + abs($restW - $restG / $n)) / 2;
        check($tv < 0.06, "$what: total variation $tv from the host's probabilities (" . count($want) . ' candidates)');
    }
    check(Sampler::uniform(7, 3) === Sampler::uniform(7, 3) && Sampler::uniform(7, 3) !== Sampler::uniform(7, 4), 'uniform(): the same seed and counter, the same number');
});
