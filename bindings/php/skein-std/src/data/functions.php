<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\data;

/*
 * Documents are a list of strings in a fixed order (their index is a document's identity: the Loader's order, its resumable position and the
 * train/validation split refer to it). Reading them from files is the caller's: plain PHP, or charm/jsonl, charm/csv, charm/parquet.
 */

/**
 * a seeded split by documents: [train, validation], $fraction of the documents (at least one) in the validation set, chosen by the seed; both keep
 * the documents' original order
 *
 * @param list<string> $docs
 * @return array{list<string>, list<string>}
 */
function split(array $docs, float $fraction, int $seed = 0): array
{
    $n = count($docs);
    $nv = max(1, (int)round($n * $fraction));
    $order = (new \Random\Randomizer(new \Random\Engine\PcgOneseq128XslRr64($seed)))->shuffleArray($n ? range(0, $n - 1) : []);
    $val = array_flip(array_slice($order, 0, $nv));
    $a = $b = [];
    foreach ($docs as $i => $d) if (isset($val[$i])) $b[] = $d; else $a[] = $d;
    return [$a, $b];
}

/**
 * Two interleaving half circles in the plane (scikit-learn's make_moons): a small dataset for a first classifier. $n points, half on each moon
 * (label 0: the upper one, 1: the lower), evenly spaced along it, with Gaussian noise of standard deviation $noise from a seeded Rng (the same
 * points on every machine). Returns 'points' (Float32 [n, 2]) and 'labels' (Int64 [n]).
 *
 * @return array{points: \Buffers\Tensor, labels: \Buffers\Tensor}
 */
function two_moons(int $n = 200, float $noise = 0.1, int $seed = 0): array
{
    $outer = intdiv($n, 2);
    $inner = $n - $outer;
    $xy = []; $labels = [];
    for ($i = 0; $i < $outer; $i++) { $t = M_PI * $i / max(1, $outer - 1); array_push($xy, cos($t), sin($t)); $labels[] = 0; }
    for ($i = 0; $i < $inner; $i++) { $t = M_PI * $i / max(1, $inner - 1); array_push($xy, 1.0 - cos($t), 0.5 - sin($t)); $labels[] = 1; }
    $noisy = \Skein\nn\init\normal([$n, 2], new \Skein\train\Rng($seed), 0.0, $noise)->toArray();
    $p = [];
    foreach ($noisy as $i => [$dx, $dy]) array_push($p, $xy[2 * $i] + $dx, $xy[2 * $i + 1] + $dy);
    return [
        'points' => \Buffers\Buffer::fromString(pack('g*', ...$p))->view(\Buffers\DType::Float32, [$n, 2]),
        'labels' => \Buffers\Buffer::fromString(pack('q*', ...$labels))->view(\Buffers\DType::Int64, [$n]),
    ];
}
