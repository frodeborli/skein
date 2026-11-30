<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * php compare.php <skein greedy.jsonl> <reference greedy.jsonl>: per prompt the first position where Skein's greedy tokens leave the reference's
 * (vllm_general.py greedy, or llama-greedy through llama_greedy.sh: tokens, gaps and tops of the reference's raw logits). The contract
 * (Skein\models\internal\greedy_agrees, BFloat16): equal tokens, or a first difference where the reference's two best logits are within two
 * BFloat16 ulps of its best (a near-tie). Prints one JSON line; exit status 1 if a prompt breaks the contract.
 */
$rd = fn($f) => array_values(array_map(fn($l) => json_decode($l, true, 8, JSON_THROW_ON_ERROR), array_filter(file($f, FILE_IGNORE_NEW_LINES), fn($l) => str_starts_with($l, '{"prompt"'))));
[$got, $ref] = [$rd($argv[1]), $rd($argv[2])];
if (!$got || count($got) !== count($ref)) { echo json_encode(['error' => 'prompts: ' . count($got) . ' against ' . count($ref)]), "\n"; exit(1); }
$firsts = $bad = []; $pos = 0;
foreach ($ref as $k => $r) {
    $g = $got[$k]['tokens']; $first = null;
    foreach ($r['tokens'] as $i => $t) if (($g[$i] ?? null) !== $t) { $first = $i; break; }
    $pos += $first ?? count($r['tokens']);
    if ($first === null) { $firsts[] = null; continue; }
    $tie = 2 * 2 ** (floor(log(max(abs($r['tops'][$first]), 1e-3), 2)) - 7);
    $firsts[] = [$first, round($r['gaps'][$first], 4)];
    if ($r['gaps'][$first] > $tie) $bad[] = sprintf('prompt %d token %d: %d instead of %d, the two best %.4f apart (a near-tie: %.4f)', $k, $first, $g[$first] ?? -1, $r['tokens'][$first], $r['gaps'][$first], $tie);
}
echo json_encode(['prompts' => count($ref), 'equal_positions' => $pos, 'first_difference_and_gap' => $firsts, 'contract' => $bad ? 'BROKEN' : 'kept', 'broken' => $bad]), "\n";
exit($bad ? 1 : 0);
