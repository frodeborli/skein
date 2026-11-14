<?php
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
